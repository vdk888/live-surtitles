"""Parallel Matcher v1 — Time-Prior Score Fusion.

Spec: PARALLEL_MATCHER_V1_SPEC.md (locked 2026-05-09).

This module implements an aggregator that runs T1 (token-overlap) AND T2
(semantic) AND T3 (pace projection) AS PARALLEL SCORING SIGNALS for every
chunk — instead of the existing sequential cascade where T2 and T3 only
fire after the cascade depth gates.

Key idea: T3's pace projection is repurposed from "panic mode rescue" into
a Bayesian PRIOR — `time_proximity(seg, expected_seg, pace)` is a
bell-shaped weighting that says "how plausible is this seg given the
actor's pace × elapsed time?". For each candidate seg, we compute:

    fused = max(t1_conf, t2_sim) × time_proximity(seg, expected_seg, pace)

and pick the highest-scoring seg above a fused threshold.

This is BEHIND a feature flag (`parallel_matching_enabled` in config.json,
default OFF). When OFF, the existing sequential pipeline runs unchanged.

The +58 incident regression (2026-05-08): T1 was finding the right answer
(seg 252) but blocked by anti-skip; T3's panic mode then over-rotated to
seg 299 because it picked argmax similarity in a wide scan. With the time
prior in the LOOP, seg 299 (44 segs from expected) is near-zeroed and
seg 252 (3 segs from expected) wins.
"""
from __future__ import annotations

import math
from typing import Optional

# We import these lazily to avoid circular imports — server.py imports this
# module inside _process when the flag is on, but we also need access to
# the helper functions and embeddings module. Importing at module top-level
# is fine because by the time the aggregator is called, server.py has
# already finished defining its module-level names.
import server
import embeddings as emb_tier2


# ─── Public function 0: skip-scaled likelihood floor (v1.1, runaway fix) ─

# v1.1 (2026-05-09 02:30): two-tier gate to fix runaway-anchor failure
# observed in the 2026-05-09 01:45 replay. With the original v1 design,
# pre-show theater audio ("Bienvenue au spectacle, montre connectée") at
# faint T2 sim ~0.50 produced fused = 0.50 × ~1.0 = 0.50, above the flat
# 0.40 threshold. Each spurious match re-anchored the projection forward,
# so the next chunk's expected_seg was projected from the WRONG anchor →
# next spurious match → 5 minutes in, current_pos was at seg 300 while
# the actor was at seg 22-24.
#
# The fix: ADD a per-skip likelihood floor to the existing fused-score
# threshold. Marginal evidence (T1 conf ~0.50, T2 sim ~0.50) is fine for
# small jumps (skip ≤ 2) but far jumps require stronger raw evidence,
# regardless of how high time-proximity inflates the fused score.
#
# Two-tier gate:
#   ACCEPT iff fused_score ≥ base_threshold (existing 0.40)
#       AND  base_likelihood ≥ likelihood_floor(skip)
# where base_likelihood = max(t1_conf, t2_sim) — the raw signal before
# the time-proximity multiplier.
#
# The +58 incident (2026-05-08) regression scenario survives this gate:
# at skip=11 with T1 conf 0.62, the floor is 0.62 → 0.62 ≥ 0.62 passes
# (edge case by design). The 0.50-sim runaway scenario fails: at skip=12
# the floor is 0.62 → 0.50 < 0.62 → REJECTED.

def likelihood_floor_for_skip(skip_count: int, base: float = 0.40) -> float:
    """Per-skip-count base-evidence floor. Anti-skip philosophy applied
    to the RAW likelihood (max(t1_conf, t2_sim)) rather than the fused
    score: marginal evidence is OK at skip ≤ 2 but far jumps require
    stronger evidence to prevent the runaway-anchor feedback loop
    observed 2026-05-09 01:45 in the v1 replay.

    Floors:
      skip ≤ 2:  base (0.40)   — small jumps, cheap evidence is fine
      skip 3-5:  0.55          — medium jumps need moderate evidence
      skip 6+:   0.62          — far jumps need strong evidence
                                  (matches +58-fix's T1 conf 0.62 edge)

    `base` is the existing fused threshold (default 0.40). The skip ≤ 2
    floor reuses it so config-driven tuning still moves the small-skip
    bar in lockstep with the fused threshold. The 3-5 / 6+ floors are
    fixed (not config-driven) — they encode the runaway-fix safety
    invariant, not a tunable knob.
    """
    if skip_count <= 2:
        return base                # 0.40 default
    if skip_count <= 5:
        return 0.55
    return 0.62


# ─── Public function 1: time_proximity (pure) ────────────────────────────

def time_proximity(seg: int, expected_seg: int, pace: float,
                   tolerance_s: float = 30.0) -> float:
    """Bell-shaped weighting in [0, 1]. Peaks at expected_seg, decays
    smoothly with distance scaled by pace × tolerance_s.

    Args:
        seg: candidate segment index
        expected_seg: pace-projected segment index (T3 prior)
        pace: actor's segs/s (from _compute_live_pace)
        tolerance_s: half-width-in-time before the weighting drops to ~0.6.
            At pace 0.13 segs/s and tolerance 30s, half-width ≈ 4 segs:
            a candidate 4 segs from expected gets weight ~0.6;
            a candidate 12 segs out gets weight ~0.13.

    Returns:
        weight in [0, 1] (1.0 at expected_seg). For pace ≤ 0 (degenerate),
        returns 1.0 to signal "no useful prior" — callers fall back to
        position-only ranking.
    """
    # Degenerate pace: return constant 1.0 (no prior info → flat weighting).
    if pace <= 0:
        return 1.0
    half_width = tolerance_s * pace
    if half_width <= 0:
        return 1.0
    delta = abs(seg - expected_seg)
    z = delta / half_width
    # Gaussian: exp(-0.5 × z²)
    return math.exp(-0.5 * z * z)


# ─── Internal helpers (single-tier candidate gatherers) ──────────────────

def _t1_candidates(state, transcription: str,
                   expected_seg: Optional[int] = None
                   ) -> list[tuple[int, float]]:
    """Wrap server.find_match. Returns up to two (seg_idx, conf) candidates:

    1. The standard call from state.current_pos.
    2. (v1.2 fix, 2026-05-09 02:25): when expected_seg is significantly
       ahead of current_pos (> match_window_forward), a SECOND call from
       a virtual current_pos near expected_seg, so T1 covers BOTH the
       matcher's view AND the time-projection's view.

    Why: weak matches don't re-anchor projection (the v1.1 runaway fix),
    so current_pos can lag the actor. T1's window is current_pos±15 — if
    actor is 30 segs ahead, T1 looks behind. Result: skip>4 misses
    (run7: +37 jumps where actor delivered 37 lines without T1 catching
    any). The fix adds a forward-shifted scan whenever expected_seg
    suggests the actor is past T1's normal window.

    Deduplicate by seg_idx, keep highest conf.
    """
    if not state.segments:
        return []
    cfg = getattr(server, "CFG", {})
    fwd = int(cfg.get("match_window_forward", 15))

    candidates: dict[int, float] = {}

    # Pass 1 — standard scan from current_pos
    r1 = server.find_match(transcription, state.segments, state.current_pos)
    if r1 is not None:
        candidates[r1[0]] = r1[1]

    # Pass 2 (v1.2) — forward-shifted scan when projection is ahead
    if expected_seg is not None and expected_seg > state.current_pos + fwd:
        # Virtual current_pos near expected_seg. Bounded to script size.
        virtual_pos = max(0, min(len(state.segments) - 1,
                                  int(expected_seg) - fwd // 2))
        if virtual_pos > state.current_pos:
            r2 = server.find_match(transcription, state.segments, virtual_pos)
            if r2 is not None:
                seg, conf = r2
                # Keep highest conf if seen in both passes
                if seg not in candidates or conf > candidates[seg]:
                    candidates[seg] = conf

    return list(candidates.items())


def _t2_candidates(state, transcription: str,
                   prefilter: float = 0.50,
                   top_k: int = 10) -> list[tuple[int, float]]:
    """Wrap embeddings.tier2_match_in_range over a UNION scan window.
    Returns up to top_k (seg_idx, similarity) tuples above the prefilter
    threshold. Empty list on any precondition failure (no embeddings,
    short transcription, etc.).
    """
    # Tier 2 module loaded check
    if emb_tier2 is None:
        return []
    if getattr(emb_tier2, "_session", None) is None:
        return []
    if not transcription or not transcription.strip():
        return []
    if not state.segments:
        return []

    # Compute scan window — UNION of matcher's view (current_pos-based)
    # and pace projection's view (expected_seg-based). The aggregator caller
    # already computed expected_seg; we re-derive a compatible width here
    # via a fixed forward/backward span similar to the existing
    # match_window_forward.
    cfg = getattr(server, "CFG", {})
    fwd = int(cfg.get("match_window_forward", 15))
    bwd = int(cfg.get("match_window_backward", 3))
    n_segs = len(state.segments)

    start = max(0, state.current_pos - bwd)
    # Default end based on current_pos forward window. The caller widens this
    # via expected_seg through `_score_candidates_with_window` below — but
    # we do the union here for simplicity (single scan).
    end = min(n_segs, state.current_pos + fwd)

    # 2026-05-11 Step 4 compat: post-Step-3 the sequential T2 path reaches
    # up to dynamic_tier2_max_skip(state) (base 15, grows by +1/cascade tick
    # past the gate, plateau ~37 by miss=25). Mirror that here so the
    # parallel T2 scan never falls SHORT of the sequential T2's reach —
    # otherwise flipping parallel_matching_enabled would silently narrow
    # the semantic search at high cascade depths. Read defensively: the
    # function exists only when server has finished bootstrapping.
    try:
        dyn_max = int(server.dynamic_tier2_max_skip(state))  # type: ignore[attr-defined]
        end = max(end, min(n_segs, state.current_pos + dyn_max))
    except Exception:
        pass

    # Try to widen forward to cover expected_seg + 30 (the time-prior reach).
    expected_seg = getattr(state, "_pm_expected_seg_hint", None)
    if expected_seg is not None:
        end = max(end, min(n_segs, int(expected_seg) + 30))

    if start >= end:
        return []

    # Scan range — call tier2_match_in_range with low prefilter. We can't
    # easily get top-K from the existing helper (it returns a single best),
    # so we replicate its logic here by scoring the window directly.
    try:
        import numpy as np
        seg_embs = emb_tier2._segment_embeddings
        if seg_embs is None:
            return []
        q = emb_tier2.embed_text(transcription)
        if q is None:
            return []
        already_spoken = {i for i, s in enumerate(state.segments) if s.spoken}
        window = seg_embs[start:end]
        sims = window @ q.astype(np.float32)
        # Mask spoken
        for gi in already_spoken:
            if start <= gi < end:
                sims[gi - start] = -np.inf
        # Top-K above prefilter — np.argsort descending, then filter
        order = np.argsort(-sims)
        out: list[tuple[int, float]] = []
        for local_idx in order[:top_k * 2]:  # over-fetch then prune
            sim = float(sims[int(local_idx)])
            if not math.isfinite(sim):
                continue
            if sim < prefilter:
                break  # sorted descending — no more above prefilter
            out.append((start + int(local_idx), sim))
            if len(out) >= top_k:
                break
        return out
    except Exception:
        return []


def _expected_seg_and_pace(state, now: float) -> tuple[Optional[float], float]:
    """Compute (expected_seg, pace). Either may be None/0.0 if grounding
    fails — caller handles the degenerate case via time_proximity's
    pace ≤ 0 fallback.

    Uses the projection anchor (latest match ts + seg) when present. Falls
    back to show_started_at + show_start_seg origin when the anchor isn't
    set yet (pre-first-match). Returns (None, 0.0) if neither anchor nor
    show-start are usable.
    """
    pace_result = server._compute_live_pace(state, now)
    pace = pace_result[0] if pace_result is not None else 0.0
    # Even if pace_result has low confidence, we still use the pace —
    # time_proximity will widen tolerance if pace is high, narrow if low.
    # The fused threshold gate prevents bad outcomes.
    if pace_result is None or pace <= 0:
        return (None, 0.0)

    has_proj_anchor = (
        getattr(state, "_projection_anchor_at", None) is not None
        and getattr(state, "_projection_anchor_seg", None) is not None
    )
    if has_proj_anchor:
        elapsed = now - state._projection_anchor_at
        expected = state._projection_anchor_seg + elapsed * pace
        return (float(expected), float(pace))

    # Fallback: show-start origin
    if state.show_started_at is not None and state.show_start_seg is not None:
        elapsed = now - state.show_started_at
        expected = state.show_start_seg + elapsed * pace
        return (float(expected), float(pace))

    return (None, 0.0)


def _score_candidates(t1_cands: list[tuple[int, float]],
                       t2_cands: list[tuple[int, float]],
                       expected_seg: Optional[float],
                       pace: float,
                       tolerance_s: float,
                       ) -> list[tuple[int, float, float]]:
    """For each unique seg in T1 ∪ T2, compute:

        fused = max(t1_conf, t2_sim) × time_proximity(seg, expected_seg, pace)

    Returns a list of (seg_idx, fused_score, base_evidence) tuples sorted
    by fused_score descending. base_evidence is max(t1_conf, t2_sim) — kept
    around for logging / inspection.
    """
    # Build a per-seg max evidence map
    evidence: dict[int, float] = {}
    for seg, conf in t1_cands:
        evidence[seg] = max(evidence.get(seg, 0.0), float(conf))
    for seg, sim in t2_cands:
        evidence[seg] = max(evidence.get(seg, 0.0), float(sim))

    if not evidence:
        return []

    scored: list[tuple[int, float, float]] = []
    for seg, base in evidence.items():
        if expected_seg is None:
            # No prior info — treat as flat 1.0 prior
            prior = 1.0
        else:
            prior = time_proximity(seg, int(round(expected_seg)),
                                    pace, tolerance_s=tolerance_s)
        fused = base * prior
        scored.append((seg, fused, base))

    scored.sort(key=lambda t: t[1], reverse=True)
    return scored


def _has_strong_evidence(idx: int,
                         skip_count: int,
                         t1_cands: list[tuple[int, float]],
                         t2_cands: list[tuple[int, float]],
                         t1_conf_threshold: float = 0.70) -> bool:
    """Whether the match at `idx` warrants RE-ANCHORING the projection.

    v1.1 fix (2026-05-09): a match can be ACCEPTED (advance current_pos,
    broadcast subtitle) without being STRONG enough to re-anchor pace
    projection. Weak/medium-evidence matches still display, but the
    pace anchor stays pinned to the last STRONG-evidence match — this
    prevents the runaway feedback loop where each spurious match
    re-anchored projection forward and biased the next chunk's
    expected_seg into agreeing with the next spurious match.

    Strong evidence iff ANY of:
      1. skip_count ≤ 2 — small jumps always re-anchor; cheap evidence
         is fine for incremental progress (the common case).
      2. T1 conf at idx ≥ t1_conf_threshold (default 0.70) — token
         overlap is strong on its own; tier 1 has earned a re-anchor.
      3. T1 candidate at idx AND T2 candidate within ±2 segs of idx —
         independent corroboration: two tiers agree on roughly the same
         seg, that's strong combined evidence.

    Otherwise return False — the caller should accept the match but skip
    the re-anchor (and skip feeding pace history).
    """
    if skip_count <= 2:
        return True
    # Strong T1 alone
    for seg, conf in t1_cands:
        if seg == idx and float(conf) >= t1_conf_threshold:
            return True
    # T1 + T2 corroboration within ±2 segs
    t1_segs = {seg for seg, _ in t1_cands}
    if idx in t1_segs:
        t2_near = any(abs(seg - idx) <= 2 for seg, _ in t2_cands)
        if t2_near:
            return True
    return False


# ─── Public function 2: parallel_match (aggregator) ─────────────────────

def parallel_match(state, transcription: str, now: float
                   ) -> Optional[tuple[int, float, bool]]:
    """Aggregator. Returns (seg_idx, fused_score, is_strong_evidence) on
    success, None otherwise.

    v1.1 (2026-05-09 02:30): the return tuple now carries
    `is_strong_evidence`. When True, the caller SHOULD re-anchor the
    projection on this match. When False, the caller should ACCEPT the
    match (advance current_pos, broadcast subtitle) but should NOT call
    `_reanchor_on_match` and should NOT feed pace history. This keeps
    the pace anchor pinned to the last strong-evidence match, preventing
    the runaway feedback loop observed in the 2026-05-09 01:45 replay.

    Pure-ish: only READS state. The caller is responsible for state
    mutations (advance current_pos, conditionally re-anchor projection,
    mark spoken, broadcast, increment counters, etc.) — same contract
    as find_match.

    Reads:
      state.segments, state.current_pos
      state._projection_anchor_at, _projection_anchor_seg
      state._pace_history, state.show_started_at, state.show_start_seg

    Decision logic (v1.1):
      1. Compute expected_seg + pace via _expected_seg_and_pace.
      2. Gather T1 candidates via find_match (single best).
      3. Gather T2 candidates via embeddings (top-K above prefilter).
      4. Score with time_proximity prior → fused score.
      5. Pick best. Reject if any of:
           - fused < FUSED_THRESHOLD (existing gate)
           - base likelihood < likelihood_floor(skip) (v1.1 runaway gate)
           - seg violates max_jump_cap (current_pos + MAX_RESCUE_FORWARD_JUMP)
           - seg < current_pos (backward regression)
      6. Determine is_strong_evidence via _has_strong_evidence.

    Config keys (read from server.CFG with spec-default fallbacks):
      parallel_match_fused_threshold (0.40) — the base for both gates
      parallel_match_time_tolerance_s (30.0)
      parallel_match_t2_prefilter_threshold (0.50)
      parallel_match_t2_top_k (10)
    """
    if not state.segments:
        return None

    cfg = getattr(server, "CFG", {})
    fused_threshold = float(cfg.get("parallel_match_fused_threshold", 0.40))
    tolerance_s = float(cfg.get("parallel_match_time_tolerance_s", 30.0))
    t2_prefilter = float(cfg.get("parallel_match_t2_prefilter_threshold", 0.50))
    t2_top_k = int(cfg.get("parallel_match_t2_top_k", 10))

    # Step 1 — pace projection
    expected_seg, pace = _expected_seg_and_pace(state, now)

    # Pass expected_seg as a hint into _t2_candidates so the scan window
    # widens to cover the projection's view in addition to the matcher's view.
    state._pm_expected_seg_hint = expected_seg

    try:
        # Step 2 — T1 candidates (v1.2: forward-shifted scan when projection
        # is ahead of current_pos; covers the actor when weak-evidence
        # matches have advanced display but kept time anchor pinned).
        t1 = _t1_candidates(state, transcription, expected_seg=expected_seg)
        # Step 3 — T2 candidates (top-K)
        t2 = _t2_candidates(state, transcription,
                             prefilter=t2_prefilter, top_k=t2_top_k)
    finally:
        # Don't leave the hint dangling on state.
        try:
            del state._pm_expected_seg_hint
        except AttributeError:
            pass

    if not t1 and not t2:
        return None

    # Step 4 — score
    scored = _score_candidates(t1, t2, expected_seg, pace, tolerance_s)
    if not scored:
        return None

    # Step 5 — pick best, apply gates
    best_seg, best_fused, best_base = scored[0]

    # Gate A — fused-score threshold (existing v1 gate)
    if best_fused < fused_threshold:
        return None

    # Gate B (v1.1, runaway fix) — per-skip likelihood floor on the RAW
    # base evidence (max(t1_conf, t2_sim) before the time-proximity
    # multiplier). Skip is measured from current_pos (matches the
    # `pm_skip = idx - state.current_pos` convention used in server.py
    # and the +58 incident analysis).
    skip_count = int(best_seg) - int(state.current_pos)
    floor = likelihood_floor_for_skip(skip_count, base=fused_threshold)
    if best_base < floor:
        return None

    # Max-jump cap — same safety net as the sequential path's
    # MAX_RESCUE_FORWARD_JUMP. Use max(current_pos, projection_anchor_seg)
    # as the last-known position so we don't double-penalize a confirmed
    # forward leap that hasn't yet propagated to current_pos.
    last_known = int(state.current_pos)
    proj_seg = getattr(state, "_projection_anchor_seg", None)
    if proj_seg is not None:
        last_known = max(last_known, int(proj_seg))
    max_jump = int(getattr(server, "MAX_RESCUE_FORWARD_JUMP", 60))
    if best_seg > last_known + max_jump:
        return None
    # Also enforce that the candidate is not behind a sane backward bound —
    # we don't allow regressions to already-spoken segs (their `spoken` flag
    # already filters them out of T1/T2 scans, but defensively reject any
    # backward candidate to keep the "monotonic forward" invariant).
    if best_seg < state.current_pos:
        # Backward candidate — could happen if T2 returns a low-cost
        # unspoken seg before current_pos. Reject.
        return None

    # Strong-evidence determination (v1.1) — gates whether caller should
    # re-anchor projection on this match.
    is_strong = _has_strong_evidence(int(best_seg), skip_count, t1, t2)

    return (int(best_seg), float(best_fused), bool(is_strong))
