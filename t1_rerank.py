"""T1.5 reranker — Phase 1 foundation (2026-05-11), Phase 2 closeness
prior (2026-05-11), and Phase 3c BGE cross-encoder wiring (2026-05-11).

Sibling reranker that runs after T1's top-K candidate scoring (see
`server.find_match_topk`). The reranker takes T1's top-K and re-orders /
re-scores them using extra signals beyond raw text similarity.

Phased rollout (per MATCHER_AUDIT_2026-05-10.md / T1_RERANK_PHASE3_PLAN.md):

    Phase 1 (DONE, 2026-05-11) — foundation only:
        - Stub `rerank_candidates(...)` returned input unchanged.
        - Wired in `_process` behind `t1_rerank_enabled` flag (default OFF).

    Phase 2 (DONE, 2026-05-11) — closeness prior, no ML:
        For each candidate (seg_idx, t1_score):
            distance = |seg_idx - expected_seg|
            prior    = exp(-(distance / tau)**2)    # Gaussian kernel
            score'   = t1_score * (alpha + beta * prior)

        - `expected_seg` is supplied by the caller (server.py computes it
          via `_empirical_expected_with_anchor` once per chunk). Passing
          it in keeps `t1_rerank.py` decoupled from AppState (no circular
          import). When `expected_seg is None` (pre-show / pre-anchor),
          the closeness multiplier is dropped (identity).

    Phase 3c (THIS FILE, 2026-05-11) — BGE cross-encoder fusion:
        Adds a third, optional multiplier driven by a cross-encoder logit:

            bge_mult = clamp(
                2 * sigmoid(bge_score / temperature) * weight + (1 - weight),
                0.5, 2.0,
            )

        - `bge_reranker is None`         -> bge_mult = 1.0 (signal absent)
        - `bge_weight == 0`              -> bge_mult = 1.0 (signal disabled)
        - `bge_weight == 1`              -> bge_mult in [0.5, 2.0], driven
                                            entirely by the sigmoid
        - intermediate weight values     -> bge_mult mixes the sigmoid map
                                            with identity 1.0 (1 - weight)
                                            then clamps to [0.5, 2.0].

        The final fused score is:

            final_score = t1_score * closeness_mult * bge_mult

        The BGE reranker is OPTIONAL: callers in production gate it behind
        `t1_rerank_bge_enabled` AND a streak threshold (Phase 3c risk #1:
        the CPU inference is shared with Parakeet streaming, so we only
        fire it on deep cascades where the closeness prior alone isn't
        cutting it). When the gate is closed, callers pass
        `bge_reranker=None` and the function behaves identically to
        Phase 2.

    Phase 4 — flip `t1_rerank_enabled` default-ON after measurable
        improvement on skip>4 / RESCUE_FAILED counts.

Design contract for `rerank_candidates`:

    Input:
        candidates : list[tuple[int, float]]
            Top-K T1 candidates from `find_match_topk`, sorted by raw T1
            score descending. Each tuple is (segment_idx, t1_score).
        transcription : str
            Raw transcription text — for Phase 3c this is the SMEAR
            query (concatenation of recent NO_MATCH transcripts) that the
            BGE cross-encoder will score against each candidate's text.
            Pass a single chunk if smear is disabled; pass the smear
            string if smear is on.
        state : object
            The global AppState (reserved for future phases that may read
            extra attributes; not used by the Phase 2/3c rescorers since
            `expected_seg` and `bge_reranker` are supplied explicitly).
        expected_seg : int | None
            The empirical / live-pace expected segment index for "now".
            Comes from `server._empirical_expected_with_anchor`. When None
            (no anchor yet, pre-show), the closeness multiplier collapses
            to 1.0 (identity).
        alpha : float
            Base retention weight on the closeness multiplier (default 0.5).
        beta : float
            Maximum closeness-prior boost at distance 0 (default 0.5).
        tau : float
            Distance (in segs) at which the Gaussian prior decays to 1/e
            (default 5.0).
        bge_reranker : object | None
            An optional BGEReranker instance (see `bge_rerank.BGEReranker`).
            When None, the BGE multiplier is 1.0 and behavior matches
            Phase 2 exactly.
        bge_temperature : float
            Logit-to-multiplier sigmoid temperature (default 4.0). Larger
            values flatten the sigmoid; smaller values sharpen it. Tuned
            offline on past replays (see Phase 3e in the plan).
        bge_weight : float
            Multiplier weight in [0, 1] blending sigmoid map with identity:
                weight=0 -> bge_mult = 1.0 (signal disabled)
                weight=1 -> bge_mult driven entirely by sigmoid (then
                             clamped to [0.5, 2.0])
            Defaults to 1.0; production may tune down to soften the BGE
            effect.

    Output:
        list[tuple[int, float]]
            Reranked candidates, sorted by reranker score descending.
            Length == len(input). Same segment indices, possibly reordered
            and rescored.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence


# Default config knobs — overridable per-call (callers in server.py read
# them from CFG and pass them in). Mirrored in config.json:
#   t1_rerank_alpha, t1_rerank_beta, t1_rerank_tau, t1_rerank_bge_temperature,
#   t1_rerank_bge_weight, t1_rerank_smear_chunks.
_DEFAULT_ALPHA = 0.5
_DEFAULT_BETA = 0.5
_DEFAULT_TAU = 5.0
_DEFAULT_BGE_TEMPERATURE = 4.0
_DEFAULT_BGE_WEIGHT = 1.0
# 2026-05-11 tune: dropped 4 → 2 after debug-log analysis showed the
# 4-chunk smear was too noisy for BGE (mixed words from segs 7+8+9 plus
# Parakeet hallucinations like "l'île", "H de cet enfant" — BGE returned
# logits in [-11, -4] across all candidates because no single seg
# matched the smear). 2 chunks gives BGE more semantic context than a
# single 250ms fragment without merging too many distinct segments.
_DEFAULT_SMEAR_CHUNKS = 2

# Phase 3c: bounds on the BGE multiplier.
# 2026-05-11 tune: raised MIN 0.5 → 0.8 after debug-log analysis showed
# the 0.5 floor was actively HALVING fused scores when BGE returned
# negative logits (frequent on noisy Parakeet input). That punished
# candidates rather than ignoring an absent signal. 0.8 means a bad BGE
# verdict reduces by at most 20%, which is "down-weight" not "punish".
# 2.0 ceiling preserved to prevent runaway boost.
_BGE_MULT_MIN = 0.8
_BGE_MULT_MAX = 2.0

# Phase 3c: cap the smear-query length at ~1000 characters (rough proxy
# for ~256 BGE tokens of multilingual French). The BGE tokenizer truncates
# to its own `query_max_len` (64 by default) anyway, but capping in chars
# bounds the work the tokenizer has to do and keeps logs tidy.
_DEFAULT_SMEAR_CHAR_CAP = 1000


def closeness_prior(distance: float, tau: float = _DEFAULT_TAU) -> float:
    """Gaussian closeness prior: exp(-(distance / tau)**2).

    Pure math helper, exposed for unit testing.

    Properties:
        prior(0)        == 1.0
        prior(tau)      == 1/e ≈ 0.3679
        prior(3*tau)    ≈ 1.23e-4 (numerically tiny but non-negative)

    Numerical stability: for |distance| very large, (distance/tau)**2
    can overflow `math.exp` to underflow-to-0; we guard so the return is
    always in [0.0, 1.0] without raising.
    """
    if tau <= 0:
        # Degenerate config: zero-width prior — only distance 0 gets any
        # boost. Use a step function rather than raising.
        return 1.0 if distance == 0 else 0.0
    # Square the normalized distance. For very large values, exp(-huge)
    # underflows cleanly to 0.0, which is the desired limit.
    z = (distance / tau) ** 2
    if z > 700.0:  # exp(-700) is already below smallest float
        return 0.0
    return math.exp(-z)


def _sigmoid(x: float) -> float:
    """Numerically stable scalar sigmoid: 1 / (1 + exp(-x)).

    For very large |x|, naive exp would overflow / underflow; we branch
    on the sign of x so the exponent is never positively huge.
    """
    if x >= 0:
        # exp(-x) is in (0, 1], no overflow.
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    # x < 0: rearrange to exp(x) / (1 + exp(x)) — exp(x) is in (0, 1].
    z = math.exp(x)
    return z / (1.0 + z)


def bge_multiplier(
    bge_score: float,
    temperature: float = _DEFAULT_BGE_TEMPERATURE,
    weight: float = _DEFAULT_BGE_WEIGHT,
) -> float:
    """Map a BGE cross-encoder logit to a bounded multiplier in [0.5, 2.0].

    Formula:
        m_raw = 2 * sigmoid(bge_score / temperature)        # in (0, 2)
        m_mix = m_raw * weight + (1 - weight)               # weighted blend
        m_clamped = clamp(m_mix, 0.5, 2.0)

    Properties:
        - weight == 0 -> always returns 1.0 (signal disabled).
        - weight == 1 and bge_score == 0 -> returns 1.0 (sigmoid(0)=0.5).
        - large positive bge_score (>>0) and weight=1 -> approaches 2.0.
        - large negative bge_score (<<0) and weight=1 -> approaches 0.0,
          then clamped to 0.5.
        - temperature controls slope; larger temp -> flatter map.

    Pure math helper, exposed for unit testing.
    """
    if weight <= 0.0:
        return 1.0
    if temperature <= 0.0:
        # Degenerate config: treat as a hard step at bge_score == 0.
        if bge_score > 0:
            raw = 2.0
        elif bge_score < 0:
            raw = 0.0
        else:
            raw = 1.0
        m_mix = raw * weight + (1.0 - weight)
        return max(_BGE_MULT_MIN, min(_BGE_MULT_MAX, m_mix))
    raw = 2.0 * _sigmoid(bge_score / temperature)
    m_mix = raw * weight + (1.0 - weight)
    return max(_BGE_MULT_MIN, min(_BGE_MULT_MAX, m_mix))


def _build_smear_query(
    state: Any,
    current_transcription: str,
    n_chunks: int = _DEFAULT_SMEAR_CHUNKS,
    char_cap: int = _DEFAULT_SMEAR_CHAR_CAP,
) -> str:
    """Build a multi-chunk "smear" query for the BGE cross-encoder.

    Joris locked decision (T1_RERANK_PHASE3_PLAN.md §"Decisions locked"):
    instead of feeding a single Parakeet chunk (~1s of audio, often 2-4
    word fragments) to the cross-encoder, we concatenate the last N
    NO_MATCH transcripts plus the current one. More semantic signal for
    a one-time inference cost.

    Algorithm:
        1. Read `state._recent_no_match_transcripts` (deque maintained
           by server.py on every NO_MATCH event).
        2. Take the last `n_chunks` entries.
        3. Join them with " ".
        4. Append the current transcription.
        5. Trim trailing whitespace; cap total length at `char_cap`
           characters (truncate from the LEFT, keeping the most recent
           tail — current_transcription is the strongest signal).

    Edge cases:
        - No buffer attribute / empty buffer -> returns just
          `current_transcription` (stripped).
        - `current_transcription` empty/None -> returns the join of the
          last n_chunks (or "" if buffer also empty).
        - `n_chunks <= 0` -> returns just `current_transcription`.

    Returns a single string. May be empty if both buffer AND current are
    empty (BGEReranker.score handles "" by returning neutral logits).
    """
    cur = (current_transcription or "").strip()
    if n_chunks <= 0:
        return cur[-char_cap:] if cur else ""

    buf = getattr(state, "_recent_no_match_transcripts", None)
    recent: list[str] = []
    if buf is not None:
        try:
            # deque supports slicing via list(); empty list if empty.
            recent = [str(t).strip() for t in list(buf)[-int(n_chunks):]]
            recent = [t for t in recent if t]
        except Exception:  # noqa: BLE001 — defensive against odd state types
            recent = []

    parts = recent + ([cur] if cur else [])
    joined = " ".join(parts).strip()
    if len(joined) > char_cap:
        # Truncate from the left so the freshest (right-hand) text wins.
        joined = joined[-char_cap:]
    return joined


def rerank_candidates(candidates: list[tuple[int, float]],
                       transcription: str,
                       state: Any,
                       expected_seg: Optional[int] = None,
                       alpha: float = _DEFAULT_ALPHA,
                       beta: float = _DEFAULT_BETA,
                       tau: float = _DEFAULT_TAU,
                       bge_reranker: Any = None,
                       bge_temperature: float = _DEFAULT_BGE_TEMPERATURE,
                       bge_weight: float = _DEFAULT_BGE_WEIGHT,
                       debug_callback: Optional[Any] = None) -> list[tuple[int, float]]:
    """Rerank T1 candidates by fusing T1 score, closeness prior, and BGE.

    Final score per candidate:

        final = t1_score * closeness_mult * bge_mult

    where:

        closeness_mult = alpha + beta * exp(-(d/tau)**2)
                         (with d = |seg_idx - expected_seg|; identity 1.0
                         when expected_seg is None)

        bge_mult = clamp(
            2 * sigmoid(bge_score / bge_temperature) * bge_weight
              + (1 - bge_weight),
            0.5, 2.0,
        )                 (identity 1.0 when bge_reranker is None or
                          bge_weight == 0)

    Returns the re-sorted list (descending by final score).

    Edge cases (no-op identity):
        - Empty `candidates` -> returns [].
        - All three signals collapsed to identity (expected_seg=None,
          bge_reranker=None or bge_weight=0) -> returns a defensive copy
          of `candidates` unchanged (preserving Step-5 behavior and
          Phase 2 fall-through).

    Phase 3c notes:
        - When `bge_reranker` is provided, this function calls
          `bge_reranker.score(transcription, [seg for seg, _ in candidates])`
          ONCE, batching all candidates into a single ORT call (see
          BGEReranker.batch_size, default 16). Per-call latency is logged
          inside BGEReranker.
        - The caller is responsible for the streak gate (skipping the
          BGE call entirely on shallow cascades). When the gate is
          closed, pass `bge_reranker=None`.
        - `bge_reranker.score` returning fewer scores than candidates
          would indicate a contract bug; we defensively pad with 0.0
          (neutral logit) to avoid an IndexError on the hot path.
    """
    # Empty short-circuit — preserve Step-5 identity behavior so this
    # function is safe to enable even before the show starts.
    if not candidates:
        return []

    use_closeness = expected_seg is not None
    use_bge = bge_reranker is not None and bge_weight > 0.0
    if not use_closeness and not use_bge:
        # No signal beyond the raw T1 score — defensive copy, preserve
        # order. Matches Phase 2's pre-anchor behavior.
        return list(candidates)

    # Compute BGE scores ONCE per call (single batched inference).
    bge_scores: list[float] = []
    if use_bge:
        seg_indices = [int(s) for s, _ in candidates]
        try:
            raw = bge_reranker.score(transcription or "", seg_indices)
            bge_scores = list(raw) if raw is not None else []
        except Exception:  # noqa: BLE001 — never let BGE failure abort the chunk
            # Bury the failure on the hot path; the caller's startup
            # logic logged the model state. Falling back to closeness-only.
            bge_scores = []
        # Defensive padding: if BGE returned fewer scores than candidates
        # (or threw and we swallowed it), pad with neutral logit 0.0.
        if len(bge_scores) < len(candidates):
            bge_scores = bge_scores + [0.0] * (len(candidates) - len(bge_scores))

    # Defensive copy and rescore.
    rescored: list[tuple[int, float]] = []
    debug_rows: list[dict] = [] if debug_callback is not None else []
    for i, (seg_idx, t1_score) in enumerate(candidates):
        # Closeness multiplier.
        if use_closeness:
            distance = abs(int(seg_idx) - int(expected_seg))
            prior = closeness_prior(distance, tau=tau)
            closeness_mult = alpha + beta * prior
        else:
            distance = None
            prior = None
            closeness_mult = 1.0

        # BGE multiplier.
        if use_bge:
            raw_bge = bge_scores[i]
            bge_mult = bge_multiplier(
                raw_bge,
                temperature=bge_temperature,
                weight=bge_weight,
            )
        else:
            raw_bge = None
            bge_mult = 1.0

        new_score = t1_score * closeness_mult * bge_mult
        rescored.append((seg_idx, new_score))

        if debug_callback is not None:
            debug_rows.append({
                "seg_idx": int(seg_idx),
                "t1_score": float(t1_score),
                "distance": distance,
                "closeness_prior": prior,
                "closeness_mult": float(closeness_mult),
                "bge_raw_score": raw_bge,
                "bge_mult": float(bge_mult),
                "final_score": float(new_score),
            })

    rescored.sort(key=lambda x: x[1], reverse=True)

    # Emit debug payload after rescore so the caller sees the WINNER too.
    if debug_callback is not None:
        # Identify the winner before vs after rerank.
        t1_winner = candidates[0][0] if candidates else None
        new_winner = rescored[0][0] if rescored else None
        debug_callback({
            "transcription": str(transcription or "")[:200],
            "expected_seg": expected_seg,
            "use_closeness": use_closeness,
            "use_bge": use_bge,
            "n_candidates": len(candidates),
            "t1_winner_seg": t1_winner,
            "rerank_winner_seg": new_winner,
            "winner_changed": (t1_winner != new_winner) if (t1_winner is not None and new_winner is not None) else False,
            "alpha": alpha, "beta": beta, "tau": tau,
            "bge_temperature": bge_temperature, "bge_weight": bge_weight,
            "candidates": debug_rows,
        })

    return rescored
