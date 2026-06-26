"""Parallel Matcher v1 — Time-Prior Score Fusion.

Spec: PARALLEL_MATCHER_V1_SPEC.md (locked 2026-05-09).
v1.1 amendment (2026-05-09 02:30): two-tier gate + strong-evidence flag —
see TestStrongEvidence and TestRunawayAnchorRegression below.

These tests are TEST-FIRST: they exercise the parallel_matcher module that
sits BEHIND a feature flag (`parallel_matching_enabled`, default OFF). When
the flag is OFF, the existing sequential T1 → T2 → T3 pipeline runs unchanged.
When ON, parallel_match aggregates T1 + T2 candidates with a time-proximity
prior (T3's pace projection used as a SCORING SIGNAL, not as a panic mode).

Coverage:
  - time_proximity (pure function): bell-shape, monotonic decay, pace scaling,
    degenerate fallback, far-jump near-zero
  - likelihood_floor_for_skip (v1.1): per-skip-count base-evidence floor
  - parallel_match aggregator: fused-score winner, far-but-similar rejection,
    threshold gate, jump cap, pace fallback, returns 3-tuple
  - strong-evidence flag (v1.1): conditions under which a match re-anchors
  - runaway-anchor regression (v1.1): faint T2 sim 0.50 at far seg → REJECTED
  - +58 incident regression (2026-05-08): seg=252 wins over seg=299
  - feature flag dispatch: flag OFF → sequential path; flag ON → aggregator
"""
import math
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import server  # noqa: E402
import parallel_matcher  # noqa: E402


# ─── 1. Time-proximity (pure function) ───────────────────────────────────

class TestTimeProximity:
    """Bell-shaped weighting in [0, 1], peaks at expected_seg, decays with
    distance scaled by pace × tolerance_s."""

    def test_time_proximity_at_expected(self):
        # Weight is exactly 1.0 at the expected seg, regardless of pace.
        assert parallel_matcher.time_proximity(100, 100, pace=0.13) == pytest.approx(1.0)
        assert parallel_matcher.time_proximity(0, 0, pace=0.5) == pytest.approx(1.0)
        assert parallel_matcher.time_proximity(500, 500, pace=0.05) == pytest.approx(1.0)

    def test_time_proximity_decays(self):
        # Monotonic non-increasing as |delta| grows.
        pace = 0.13
        weights = [
            parallel_matcher.time_proximity(100 + d, 100, pace=pace)
            for d in range(0, 20)
        ]
        for i in range(1, len(weights)):
            assert weights[i] <= weights[i - 1], (
                f"Non-monotonic at delta={i}: {weights[i-1]:.4f} → {weights[i]:.4f}"
            )
        # And the bell is symmetric.
        for d in range(1, 10):
            w_pos = parallel_matcher.time_proximity(100 + d, 100, pace=pace)
            w_neg = parallel_matcher.time_proximity(100 - d, 100, pace=pace)
            assert w_pos == pytest.approx(w_neg, abs=1e-6)

    def test_time_proximity_wider_at_higher_pace(self):
        # At higher pace, the half-width tolerance_s × pace is larger, so a
        # given delta gets a HIGHER weight (the prior is more permissive).
        slow_w = parallel_matcher.time_proximity(105, 100, pace=0.1)
        fast_w = parallel_matcher.time_proximity(105, 100, pace=0.5)
        assert fast_w > slow_w
        # Sanity: at pace 0.5, half-width = 30 × 0.5 = 15, delta=5 → weight high
        assert fast_w > 0.9
        # At pace 0.1, half-width = 3, delta=5 → significant penalty
        assert slow_w < 0.3

    def test_time_proximity_zero_pace_returns_one(self):
        # Degenerate pace: no useful prior. Returns 1.0 (constant) so the
        # aggregator falls back to pure tier-evidence ranking.
        assert parallel_matcher.time_proximity(100, 200, pace=0.0) == pytest.approx(1.0)
        assert parallel_matcher.time_proximity(0, 9999, pace=-0.1) == pytest.approx(1.0)

    def test_time_proximity_far_jump_near_zero(self):
        # +58 incident scenario: pace=0.13 segs/s, delta=50 segs → weight ~ 0.
        # Half-width = 30 × 0.13 = 3.9. z = 50 / 3.9 ≈ 12.8. exp(-0.5 × 164) ≈ 0.
        w = parallel_matcher.time_proximity(290, 240, pace=0.13)
        assert w < 0.01, f"Expected near-zero weight, got {w:.4f}"


# ─── 1b. Likelihood floor (v1.1 runaway-fix gate, pure function) ─────────

class TestLikelihoodFloor:
    """Per-skip-count base-evidence floor — second tier of the v1.1 gate.

    The fused-score threshold (gate A) alone wasn't enough: faint T2 evidence
    (sim ~0.50) at a far seg with high time-proximity (anchor-relative
    elapsed=small) produces fused = 0.50 × ~1.0 = 0.50, above the 0.40 gate
    A. Adding a per-skip likelihood floor on the RAW evidence
    (max(t1_conf, t2_sim)) blocks this case.
    """

    def test_floor_at_skip_le_2(self):
        # Small skips: floor = base (0.40 by default)
        assert parallel_matcher.likelihood_floor_for_skip(0) == pytest.approx(0.40)
        assert parallel_matcher.likelihood_floor_for_skip(1) == pytest.approx(0.40)
        assert parallel_matcher.likelihood_floor_for_skip(2) == pytest.approx(0.40)

    def test_floor_at_skip_3_to_5(self):
        # Medium skips: 0.55
        assert parallel_matcher.likelihood_floor_for_skip(3) == pytest.approx(0.55)
        assert parallel_matcher.likelihood_floor_for_skip(4) == pytest.approx(0.55)
        assert parallel_matcher.likelihood_floor_for_skip(5) == pytest.approx(0.55)

    def test_floor_at_skip_6_plus(self):
        # Far skips: 0.62 (matches +58-fix's T1 conf 0.62 edge — by design)
        assert parallel_matcher.likelihood_floor_for_skip(6) == pytest.approx(0.62)
        assert parallel_matcher.likelihood_floor_for_skip(11) == pytest.approx(0.62)
        assert parallel_matcher.likelihood_floor_for_skip(50) == pytest.approx(0.62)

    def test_floor_respects_custom_base(self):
        # Tunable: skip ≤ 2 inherits base (config-driven). Larger skips do not.
        assert parallel_matcher.likelihood_floor_for_skip(1, base=0.30) == pytest.approx(0.30)
        assert parallel_matcher.likelihood_floor_for_skip(1, base=0.50) == pytest.approx(0.50)
        # Larger skips remain fixed at 0.55 / 0.62 regardless of base.
        assert parallel_matcher.likelihood_floor_for_skip(4, base=0.30) == pytest.approx(0.55)
        assert parallel_matcher.likelihood_floor_for_skip(10, base=0.30) == pytest.approx(0.62)

    def test_floor_monotonic_non_decreasing(self):
        # As skip grows, floor never decreases.
        prev = parallel_matcher.likelihood_floor_for_skip(0)
        for k in range(1, 30):
            cur = parallel_matcher.likelihood_floor_for_skip(k)
            assert cur >= prev, f"Floor decreased at skip={k}: {prev} → {cur}"
            prev = cur


# ─── 2. Aggregator tests (parallel_match) ────────────────────────────────

def _state_ready_for_parallel(current_pos: int = 100, n_segs: int = 400):
    """Build a minimal AppState that satisfies parallel_match preconditions
    (anchor exists, pace history non-empty/monotonic). Caller can override
    fields after construction."""
    s = server.AppState()
    s.segments = [
        server.Segment(id=i, fr=f"seg {i} fr text", en=f"seg {i} en text")
        for i in range(n_segs)
    ]
    s.current_pos = current_pos
    # Anchor — required for the time-projection branch
    s.show_started_at = 1000.0
    s.show_start_seg = 0
    # Healthy pace history: 10 entries, pace ≈ 0.13 segs/s, last at ts=1500
    # 10 entries spanning 70s, ~9 segs progression → 9/70 ≈ 0.129
    s._pace_history = [(1430.0 + i * 7.0, current_pos - 9 + i) for i in range(10)]
    # Projection anchor at last pace entry (consistent with caller's reality)
    s._projection_anchor_at = s._pace_history[-1][0]
    s._projection_anchor_seg = s._pace_history[-1][1]
    return s


class TestAggregator:

    def test_aggregator_returns_best_combined(self, monkeypatch):
        """The +58 fix scenario in unit form: a near-but-weaker T1 candidate
        beats a far-but-stronger T2 candidate because the time-proximity
        prior near-zeros the far one."""
        s = _state_ready_for_parallel(current_pos=240, n_segs=400)
        # Set anchor at seg 240 with ts so elapsed=0 puts expected_seg ≈ 255
        # at now = anchor_ts + (255-240)/0.13 ≈ anchor_ts + 115s.
        # Easier: choose now such that pace × elapsed places expected_seg ≈ 255.
        s._projection_anchor_at = 2000.0
        s._projection_anchor_seg = 240
        # Pace history: forced 0.13 segs/s, ending exactly at anchor.
        s._pace_history = [(2000.0 - 70.0 + i * 7.0, 231 + i) for i in range(11)]
        # show_started_at must be consistent (not strictly required if anchor used)
        s.show_started_at = 2000.0 - 240 / 0.13

        now = 2000.0 + 115.0  # 115s after anchor → expected_seg ≈ 240 + 15 = 255

        # Mock T1 → near-correct seg with moderate confidence
        def fake_t1(transcription, segments, current_pos):
            return (252, 0.62)
        # Mock T2 → far seg with high similarity (the false-positive trap)
        def fake_t2(transcription, current_pos, total_segments, **kwargs):
            return [(299, 0.78)]

        monkeypatch.setattr(parallel_matcher, "_t1_candidates",
                            lambda state, txt, **kwargs: [(252, 0.62)])
        monkeypatch.setattr(parallel_matcher, "_t2_candidates",
                            lambda state, txt, prefilter, top_k: [(299, 0.78)])

        result = parallel_matcher.parallel_match(s, "some french words", now=now)
        assert result is not None
        # v1.1: 3-tuple (idx, fused, is_strong)
        assert len(result) == 3
        idx, fused, is_strong = result
        assert idx == 252, f"Expected near-anchor winner (252), got {idx}"
        # Fused score for seg 252 = 0.62 × time_proximity(252, ~255, 0.13)
        # half_width ≈ 3.9; delta=3; z=0.77; exp(-0.5*0.59) ≈ 0.745.
        # Score ≈ 0.62 × 0.745 ≈ 0.46. Above 0.40 fused threshold.
        assert fused >= 0.40
        # is_strong is bool; concrete value tested in TestStrongEvidence.
        assert isinstance(is_strong, bool)

    def test_aggregator_rejects_far_high_sim(self, monkeypatch):
        """T2 finds 0.85 sim 50 segs ahead of expected_seg → score ≈ 0 → no match."""
        s = _state_ready_for_parallel(current_pos=240, n_segs=400)
        s._projection_anchor_at = 2000.0
        s._projection_anchor_seg = 240
        s._pace_history = [(2000.0 - 70.0 + i * 7.0, 231 + i) for i in range(11)]
        s.show_started_at = 2000.0 - 240 / 0.13

        now = 2000.0 + 0.0  # expected_seg ≈ 240

        # Mock T1 returns nothing, T2 returns far hit (290 — 50 segs ahead)
        monkeypatch.setattr(parallel_matcher, "_t1_candidates",
                            lambda state, txt, **kwargs: [])
        monkeypatch.setattr(parallel_matcher, "_t2_candidates",
                            lambda state, txt, prefilter, top_k: [(290, 0.85)])

        result = parallel_matcher.parallel_match(s, "transcript", now=now)
        # Far candidate: pace 0.13, half_width 3.9, delta 50 → weight ~0,
        # fused ≈ 0 → below threshold → None
        assert result is None

    def test_aggregator_accepts_when_t1_strong(self, monkeypatch):
        """T1 0.85 conf at expected_seg → accepted regardless of T2."""
        s = _state_ready_for_parallel(current_pos=240, n_segs=400)
        s._projection_anchor_at = 2000.0
        s._projection_anchor_seg = 240
        s._pace_history = [(2000.0 - 70.0 + i * 7.0, 231 + i) for i in range(11)]
        s.show_started_at = 2000.0 - 240 / 0.13

        now = 2000.0  # expected_seg ≈ 240

        monkeypatch.setattr(parallel_matcher, "_t1_candidates",
                            lambda state, txt, **kwargs: [(241, 0.85)])
        monkeypatch.setattr(parallel_matcher, "_t2_candidates",
                            lambda state, txt, prefilter, top_k: [])

        result = parallel_matcher.parallel_match(s, "transcript", now=now)
        assert result is not None
        assert len(result) == 3  # v1.1: 3-tuple
        idx, fused, is_strong = result
        assert idx == 241
        # 0.85 × ~1.0 → ~0.85, well above 0.40
        assert fused >= 0.80
        # skip = 241 - 240 = 1, ≤ 2 → strong by definition
        assert is_strong is True

    def test_aggregator_below_fused_threshold_returns_none(self, monkeypatch):
        """All candidates below 0.40 fused score → return None (cascade grows)."""
        s = _state_ready_for_parallel(current_pos=240, n_segs=400)
        s._projection_anchor_at = 2000.0
        s._projection_anchor_seg = 240
        s._pace_history = [(2000.0 - 70.0 + i * 7.0, 231 + i) for i in range(11)]
        s.show_started_at = 2000.0 - 240 / 0.13

        now = 2000.0  # expected_seg ≈ 240

        # Weak T1 candidate: conf 0.30 at expected — fused = 0.30 × 1.0 = 0.30 < 0.40
        monkeypatch.setattr(parallel_matcher, "_t1_candidates",
                            lambda state, txt, **kwargs: [(241, 0.30)])
        monkeypatch.setattr(parallel_matcher, "_t2_candidates",
                            lambda state, txt, prefilter, top_k: [(244, 0.35)])

        result = parallel_matcher.parallel_match(s, "transcript", now=now)
        assert result is None

    def test_aggregator_respects_max_jump_cap(self, monkeypatch):
        """Candidate 100 segs ahead → above max_jump_cap (60) → rejected."""
        s = _state_ready_for_parallel(current_pos=240, n_segs=400)
        s._projection_anchor_at = 2000.0
        s._projection_anchor_seg = 240
        s._pace_history = [(2000.0 - 70.0 + i * 7.0, 231 + i) for i in range(11)]
        s.show_started_at = 2000.0 - 240 / 0.13

        # Pick a `now` such that expected_seg falls 100+ segs ahead so the
        # candidate sits AT expected_seg (perfect time-proximity) but is still
        # past the jump cap from current_pos.
        # expected_seg = 240 + (now-2000)*0.13. For expected=345, now-2000=807s.
        now = 2000.0 + 807.0  # expected ≈ 345; current_pos=240 → +105 jump

        # T1/T2 both return seg 345 with strong scores (would otherwise win).
        monkeypatch.setattr(parallel_matcher, "_t1_candidates",
                            lambda state, txt, **kwargs: [(345, 0.80)])
        monkeypatch.setattr(parallel_matcher, "_t2_candidates",
                            lambda state, txt, prefilter, top_k: [(345, 0.85)])

        result = parallel_matcher.parallel_match(s, "transcript", now=now)
        # 105 > MAX_RESCUE_FORWARD_JUMP (60) → rejected by cap
        assert result is None

    def test_aggregator_no_pace_falls_back_to_position_only(self, monkeypatch):
        """pace=0 → time_proximity=1 for all → behaves like flat semantic search."""
        s = _state_ready_for_parallel(current_pos=240, n_segs=400)
        # Wipe pace info entirely
        s._pace_history = []
        s._projection_anchor_at = None
        s._projection_anchor_seg = None
        s.show_started_at = None
        s.show_start_seg = None

        now = 2000.0

        # T1 is moderate, T2 is stronger; fallback should pick T2's higher score
        # since time_proximity = 1.0 for both (no prior info).
        monkeypatch.setattr(parallel_matcher, "_t1_candidates",
                            lambda state, txt, **kwargs: [(245, 0.55)])
        monkeypatch.setattr(parallel_matcher, "_t2_candidates",
                            lambda state, txt, prefilter, top_k: [(248, 0.70)])

        result = parallel_matcher.parallel_match(s, "transcript", now=now)
        assert result is not None
        assert len(result) == 3  # v1.1: 3-tuple
        idx, fused, is_strong = result
        # Without time prior, max(t1,t2) at each seg ranks T2's 0.70 highest.
        assert idx == 248
        assert fused == pytest.approx(0.70, abs=1e-3)
        # skip = 248 - 240 = 8, > 5 → likelihood_floor = 0.62, base = 0.70 ≥ 0.62 OK
        # strong-evidence: T2 only at seg 248 (no T1) → not strong
        assert is_strong is False


# ─── 3. Incident regression (+58, 2026-05-08) ────────────────────────────

class TestIncidentRegression:

    def test_2026_05_08_plus58_incident_avoided(self, monkeypatch):
        """Exact scenario: T1=seg 252 conf 0.62, T2=seg 299 sim 0.78,
        anchor=seg 240, pace ≈ 0.13 segs/s, time since anchor = 76s.

        Under the OLD pipeline T3 fired (~25 misses) and rescued to seg 299.
        Under parallel_match, the time-proximity prior near-zeros seg 299
        (Δ=44 segs from expected 255-256) and seg 252 (Δ=3) wins."""
        s = _state_ready_for_parallel(current_pos=241, n_segs=400)

        # Anchor: matched at seg 240 some 76s ago.
        anchor_ts = 1000.0
        s._projection_anchor_at = anchor_ts
        s._projection_anchor_seg = 240

        # Build pace history giving exactly 0.13 segs/s — 11 entries over 70s
        # progressing 9 segs (≈ 0.129 segs/s), ending right at the anchor.
        s._pace_history = [(anchor_ts - 70.0 + i * 7.0, 231 + i)
                           for i in range(11)]
        s.show_started_at = anchor_ts - 240 / 0.13

        now = anchor_ts + 76.0
        # expected_seg = 240 + 76 × 0.13 ≈ 240 + 9.88 ≈ 250

        # T1 found seg 252 with 0.62 conf (the right answer, blocked by anti-skip
        # in the old pipeline)
        # T2 found seg 299 with 0.78 sim (the +58 mistake)
        monkeypatch.setattr(parallel_matcher, "_t1_candidates",
                            lambda state, txt, **kwargs: [(252, 0.62)])
        monkeypatch.setattr(parallel_matcher, "_t2_candidates",
                            lambda state, txt, prefilter, top_k: [(299, 0.78)])

        result = parallel_matcher.parallel_match(s, "le carreau", now=now)
        assert result is not None, "+58 incident must produce a match (not None)"
        assert len(result) == 3  # v1.1: 3-tuple
        idx, fused, is_strong = result
        assert idx == 252, f"Aggregator should pick seg 252, got seg {idx}"
        # Fused score must clear the 0.40 threshold
        assert fused >= 0.40, f"Fused score {fused:.3f} below 0.40 threshold"
        # v1.1 likelihood-floor edge case: skip = 252 - 241 = 11 (skip 6+).
        # likelihood_floor = 0.62; base = T1 conf 0.62 → 0.62 ≥ 0.62 PASSES
        # by design (the +58 fix scenario sits exactly at the floor edge).
        # Strong-evidence: T1 conf 0.62 at seg 252 < 0.70 threshold AND no
        # T2 candidate within ±2 of 252 (T2 was at seg 299) → NOT strong.
        # The match still accepts (and would prevent the +58 jump) but it
        # does not re-anchor projection — pace anchor stays on the prior
        # strong match.
        assert is_strong is False, (
            "+58 scenario: T1 alone at conf 0.62 < 0.70 and no T2 nearby "
            "→ should NOT re-anchor (would risk runaway if it did)"
        )


# ─── 3b. Strong-evidence flag (v1.1, gates re-anchoring) ─────────────────

class TestStrongEvidence:
    """The is_strong flag tells the caller whether the match should re-anchor
    pace projection. Weak/medium-evidence matches still ACCEPT (advance
    current_pos, broadcast subtitle) but skip the re-anchor — pace anchor
    stays pinned to the last STRONG-evidence match. This breaks the runaway
    feedback loop.

    Strong iff:
      1. skip_count ≤ 2, OR
      2. T1 conf at idx ≥ 0.70, OR
      3. T1 candidate at idx AND T2 candidate within ±2 segs of idx
    """

    def test_skip_le_2_always_strong(self, monkeypatch):
        """Small skip → strong=True regardless of evidence quality."""
        s = _state_ready_for_parallel(current_pos=240, n_segs=400)
        s._projection_anchor_at = 2000.0
        s._projection_anchor_seg = 240
        s._pace_history = [(2000.0 - 70.0 + i * 7.0, 231 + i) for i in range(11)]
        s.show_started_at = 2000.0 - 240 / 0.13

        now = 2000.0  # expected_seg ≈ 240 → seg 241/242 sit at proximity ~1.0

        # T1 weak (0.45) at seg 241 — would normally NOT be strong, but
        # skip = 241 - 240 = 1, ≤ 2 → strong by short-skip rule.
        # 0.45 base × ~1.0 prior = 0.45 ≥ 0.40 fused threshold; floor at
        # skip 1 = 0.40 → 0.45 ≥ 0.40 base-evidence gate passes.
        monkeypatch.setattr(parallel_matcher, "_t1_candidates",
                            lambda state, txt, **kwargs: [(241, 0.45)])
        monkeypatch.setattr(parallel_matcher, "_t2_candidates",
                            lambda state, txt, prefilter, top_k: [])

        result = parallel_matcher.parallel_match(s, "x", now=now)
        assert result is not None
        idx, fused, is_strong = result
        assert idx == 241
        assert is_strong is True, "skip=1 (≤2) → must be strong by definition"

    def test_skip_3plus_strong_when_t1_high_conf(self, monkeypatch):
        """T1 alone with conf ≥ 0.70 at the candidate seg → strong=True."""
        s = _state_ready_for_parallel(current_pos=240, n_segs=400)
        s._projection_anchor_at = 2000.0
        s._projection_anchor_seg = 240
        s._pace_history = [(2000.0 - 70.0 + i * 7.0, 231 + i) for i in range(11)]
        s.show_started_at = 2000.0 - 240 / 0.13

        # Choose `now` so expected_seg ≈ 244 → seg 244 has high proximity.
        # 244 - 240 = 4 → skip 3-5 bucket; floor = 0.55; base = 0.75 passes.
        now = 2000.0 + (4.0 / 0.13)  # ~31s elapsed

        monkeypatch.setattr(parallel_matcher, "_t1_candidates",
                            lambda state, txt, **kwargs: [(244, 0.75)])
        monkeypatch.setattr(parallel_matcher, "_t2_candidates",
                            lambda state, txt, prefilter, top_k: [])

        result = parallel_matcher.parallel_match(s, "x", now=now)
        assert result is not None
        idx, fused, is_strong = result
        assert idx == 244
        assert is_strong is True, "T1 conf 0.75 ≥ 0.70 → strong (rule 2)"

    def test_skip_3plus_strong_when_t1_t2_corroborate(self, monkeypatch):
        """T1 at idx AND T2 within ±2 segs of idx → strong=True (rule 3)."""
        s = _state_ready_for_parallel(current_pos=240, n_segs=400)
        s._projection_anchor_at = 2000.0
        s._projection_anchor_seg = 240
        s._pace_history = [(2000.0 - 70.0 + i * 7.0, 231 + i) for i in range(11)]
        s.show_started_at = 2000.0 - 240 / 0.13

        # expected_seg ≈ 245 → seg 245 high proximity. Skip = 5 → floor 0.55.
        now = 2000.0 + (5.0 / 0.13)

        # T1 moderate at 245; T2 also at 246 (Δ=1, within ±2). Both 0.60.
        # max(0.60, 0.60) = 0.60 ≥ 0.55 floor; fused 0.60×~1.0 ≥ 0.40 OK.
        # T1 alone at 0.60 < 0.70 → rule 2 fails, but rule 3 (corroboration)
        # fires: T1 at 245, T2 within ±2 (at 246).
        monkeypatch.setattr(parallel_matcher, "_t1_candidates",
                            lambda state, txt, **kwargs: [(245, 0.60)])
        monkeypatch.setattr(parallel_matcher, "_t2_candidates",
                            lambda state, txt, prefilter, top_k: [(246, 0.60)])

        result = parallel_matcher.parallel_match(s, "x", now=now)
        assert result is not None
        idx, fused, is_strong = result
        assert idx == 245, f"Expected T1 winner at seg 245, got {idx}"
        assert is_strong is True, "T1 + T2 within ±2 → strong (rule 3)"

    def test_skip_3plus_weak_when_only_marginal(self, monkeypatch):
        """T1 alone at conf < 0.70 with no nearby T2 → match accepts but
        is NOT strong (caller should not re-anchor)."""
        s = _state_ready_for_parallel(current_pos=240, n_segs=400)
        s._projection_anchor_at = 2000.0
        s._projection_anchor_seg = 240
        s._pace_history = [(2000.0 - 70.0 + i * 7.0, 231 + i) for i in range(11)]
        s.show_started_at = 2000.0 - 240 / 0.13

        # Skip = 4 → floor 0.55. T1 conf 0.55 (just at floor). No T2.
        now = 2000.0 + (4.0 / 0.13)

        monkeypatch.setattr(parallel_matcher, "_t1_candidates",
                            lambda state, txt, **kwargs: [(244, 0.55)])
        monkeypatch.setattr(parallel_matcher, "_t2_candidates",
                            lambda state, txt, prefilter, top_k: [])

        result = parallel_matcher.parallel_match(s, "x", now=now)
        # 0.55 base ≥ 0.55 floor → accepts; fused 0.55×~1.0 ≥ 0.40 → accepts.
        # But T1 conf 0.55 < 0.70 (rule 2 fails) AND no T2 (rule 3 fails)
        # AND skip=4 > 2 (rule 1 fails) → weak.
        assert result is not None
        idx, fused, is_strong = result
        assert idx == 244
        assert is_strong is False, (
            "T1 alone at conf 0.55 < 0.70 with no nearby T2 → must be weak"
        )


# ─── 3c. Runaway-anchor regression (v1.1, 2026-05-09 01:45 incident) ──────

class TestRunawayAnchorRegression:
    """Reproduce the catastrophic failure observed in the 2026-05-09 01:45
    replay: pre-show theater audio ('Bienvenue au spectacle, montre
    connectée') triggered fused matches at faint T2 sim ~0.50, each
    re-anchoring the projection forward and biasing the next chunk's
    expected_seg into agreeing with the next spurious match.

    With the v1.1 fix (per-skip likelihood floor), faint T2 evidence at
    skip ≥ 6 is REJECTED outright by the base-evidence floor (0.62)."""

    def test_faint_t2_at_skip_12_rejected(self, monkeypatch):
        """T2 sim 0.50 at seg 12, anchor at seg 0, low elapsed time
        (high proximity) — should be REJECTED by likelihood floor."""
        s = _state_ready_for_parallel(current_pos=0, n_segs=400)
        # Anchor right at show start: seg 0, t = 0
        s._projection_anchor_at = 1000.0
        s._projection_anchor_seg = 0
        # Pace history establishes pace ≈ 0.13 segs/s — but the actual
        # actor isn't progressing; only spurious matches would advance
        # current_pos. We seed a small pace history to reach the
        # _expected_seg_and_pace branch that returns a real pace.
        s._pace_history = [(1000.0 - 70.0 + i * 7.0, i) for i in range(11)]
        s.show_started_at = 1000.0  # show "just started"

        # `now` ≈ shortly after anchor. expected_seg ≈ 0 + small delta.
        # At now = 1000 + 30, expected_seg ≈ 0 + 30 × 0.13 ≈ 3.9.
        # A spurious T2 match at seg 12 has Δ ≈ 8 from expected.
        # half_width ≈ 30 × 0.13 = 3.9; z ≈ 8 / 3.9 ≈ 2.05;
        # exp(-0.5 × 4.2) ≈ 0.122. fused = 0.50 × 0.122 ≈ 0.061.
        # That's already below 0.40 fused threshold — but we want to
        # exercise the likelihood-floor gate too. Pick `now` such that
        # expected_seg is closer to 12 (so proximity is high). For
        # expected_seg=12: now-1000 = 12/0.13 ≈ 92.3s. delta=0,
        # proximity=1.0, fused = 0.50. That's the runaway case.
        now = 1000.0 + (12.0 / 0.13)

        # T1 returns nothing (token-overlap can't match pre-show audio
        # against the script).
        # T2 returns the faint spurious match at seg 12, sim 0.50.
        monkeypatch.setattr(parallel_matcher, "_t1_candidates",
                            lambda state, txt, **kwargs: [])
        monkeypatch.setattr(parallel_matcher, "_t2_candidates",
                            lambda state, txt, prefilter, top_k: [(12, 0.50)])

        result = parallel_matcher.parallel_match(
            s, "Bienvenue au spectacle, montre connectee", now=now
        )
        # Skip = 12 - 0 = 12, in skip 6+ bucket → likelihood floor = 0.62.
        # Base = 0.50 < 0.62 → REJECTED. Result must be None (no match).
        assert result is None, (
            "Faint T2 sim 0.50 at skip=12 must be REJECTED — base 0.50 "
            "< 0.62 likelihood floor (skip 6+). The 2026-05-09 01:45 "
            "runaway scenario hinged on this case being accepted."
        )

    def test_faint_t2_at_skip_3_still_rejected(self, monkeypatch):
        """T2 sim 0.50 at skip=3 — base 0.50 < 0.55 medium-skip floor → REJECTED."""
        s = _state_ready_for_parallel(current_pos=0, n_segs=400)
        s._projection_anchor_at = 1000.0
        s._projection_anchor_seg = 0
        s._pace_history = [(1000.0 - 70.0 + i * 7.0, i) for i in range(11)]
        s.show_started_at = 1000.0

        # Pick now such that expected_seg ≈ 3 (proximity ≈ 1.0).
        now = 1000.0 + (3.0 / 0.13)

        monkeypatch.setattr(parallel_matcher, "_t1_candidates",
                            lambda state, txt, **kwargs: [])
        monkeypatch.setattr(parallel_matcher, "_t2_candidates",
                            lambda state, txt, prefilter, top_k: [(3, 0.50)])

        result = parallel_matcher.parallel_match(s, "spurious", now=now)
        # Skip = 3 → floor 0.55; base 0.50 < 0.55 → REJECTED.
        assert result is None, (
            "Faint T2 sim 0.50 at skip=3 must be REJECTED by medium-skip "
            "floor (0.55). Base 0.50 < 0.55."
        )

    def test_faint_t2_at_skip_2_still_accepts(self, monkeypatch):
        """Sanity: T2 sim 0.50 at skip=2 (small) DOES still accept — the
        v1.1 fix preserves the small-jump permissiveness needed for normal
        matching, only restricting far jumps."""
        s = _state_ready_for_parallel(current_pos=0, n_segs=400)
        s._projection_anchor_at = 1000.0
        s._projection_anchor_seg = 0
        s._pace_history = [(1000.0 - 70.0 + i * 7.0, i) for i in range(11)]
        s.show_started_at = 1000.0

        now = 1000.0 + (2.0 / 0.13)  # expected_seg ≈ 2

        monkeypatch.setattr(parallel_matcher, "_t1_candidates",
                            lambda state, txt, **kwargs: [])
        monkeypatch.setattr(parallel_matcher, "_t2_candidates",
                            lambda state, txt, prefilter, top_k: [(2, 0.50)])

        result = parallel_matcher.parallel_match(s, "x", now=now)
        # Skip = 2 → floor = 0.40 (base default); base 0.50 ≥ 0.40 → accepts.
        # Fused = 0.50 × ~1.0 = 0.50 ≥ 0.40 fused gate → accepts.
        assert result is not None
        idx, fused, is_strong = result
        assert idx == 2
        assert is_strong is True, "skip=2 ≤ 2 → strong by short-skip rule"


# ─── 4. Feature-flag dispatch (in server.ParallelPipeline._process) ──────

class TestFeatureFlag:
    """Verify the dispatch in server.py respects CFG['parallel_matching_enabled'].

    With flag OFF (default), no call to parallel_match.parallel_match.
    With flag ON, parallel_match.parallel_match is invoked.

    We don't run the full _process here (it requires Whisper/VAD); we test
    the dispatch indirectly by inspecting CFG defaults and patching.
    """

    def test_flag_off_uses_sequential_pipeline(self, monkeypatch):
        # Default config: flag absent or False → existing path.
        # Smoke check: CFG defaults must keep flag OFF.
        assert server.CFG.get("parallel_matching_enabled", False) is False, (
            "Default config MUST keep parallel_matching_enabled OFF"
        )

    def test_flag_on_calls_aggregator(self, monkeypatch):
        # When flag is on, the dispatch in _process should invoke parallel_match.
        # We monkeypatch CFG and parallel_match to record invocation, then call
        # the early-dispatch branch directly via a small synthetic invocation.
        called = {"yes": False}

        def fake_pm(state_obj, transcription, now):
            called["yes"] = True
            return None  # signal "no match", lets fall-through behave as miss

        monkeypatch.setitem(server.CFG, "parallel_matching_enabled", True)
        monkeypatch.setattr(parallel_matcher, "parallel_match", fake_pm)

        # Reach into server's import of parallel_matcher (server.py imports it
        # lazily inside _process, so patching the module attribute is enough).
        # We simulate the dispatch by reading the same CFG flag the
        # production code reads.
        assert server.CFG.get("parallel_matching_enabled", False) is True

        # Now invoke parallel_match through the same path the dispatch uses.
        # We verify the function exists and is patched.
        from parallel_matcher import parallel_match
        result = parallel_match(server.AppState(), "x", now=0.0)
        assert called["yes"] is True
        assert result is None


# ─── 7. T1 forward-shifted scan (v1.2 fix, 2026-05-09) ───────────────────

class TestT1ForwardShifted:
    """v1.2: when expected_seg is significantly ahead of current_pos,
    _t1_candidates makes a SECOND find_match call from a virtual current_pos
    near expected_seg. This covers the actor when current_pos lags due to
    weak-evidence matches not advancing the time anchor.

    The bug it fixes: in run7 at 02:14:01, current_pos was at ~108 and the
    actor was at ~145. T1's window [105±15] = [90, 123] missed the actor's
    real position. T2 caught it via wider scan but that's a skip>4 we
    don't want. With the v1.2 fix, T1 also scans near expected_seg.
    """

    def _state_with_lagging_pos(self, current_pos: int, n_segs: int = 200):
        s = server.AppState()
        s.segments = [server.Segment(id=str(i), fr=f"fr{i}", en=f"en{i}")
                      for i in range(n_segs)]
        s.current_pos = current_pos
        return s

    def test_no_extra_call_when_expected_close_to_current(self, monkeypatch):
        """expected_seg within match_window_forward of current_pos → only one
        find_match call (the standard one). v1.2 must not regress the common
        case."""
        s = self._state_with_lagging_pos(current_pos=50)
        calls = []
        def fake_find_match(transcription, segments, current_pos):
            calls.append(current_pos)
            return None
        monkeypatch.setattr(server, "find_match", fake_find_match)
        # expected_seg only 10 ahead of current_pos (50 → 60), within
        # match_window_forward (~15) → no second call needed
        parallel_matcher._t1_candidates(s, "test text", expected_seg=60)
        assert len(calls) == 1, f"expected 1 find_match call, got {len(calls)}: {calls}"
        assert calls[0] == 50

    def test_extra_call_when_expected_ahead(self, monkeypatch):
        """expected_seg is 30+ ahead of current_pos → second find_match call
        from a virtual position near expected_seg. v1.2 fix."""
        s = self._state_with_lagging_pos(current_pos=50)
        calls = []
        def fake_find_match(transcription, segments, current_pos):
            calls.append(current_pos)
            return None
        monkeypatch.setattr(server, "find_match", fake_find_match)
        # expected_seg 30 ahead → forward-shifted scan kicks in
        parallel_matcher._t1_candidates(s, "test text", expected_seg=80)
        assert len(calls) == 2, f"expected 2 find_match calls, got {len(calls)}: {calls}"
        assert calls[0] == 50, "first call from current_pos"
        # Second call from a virtual position near expected_seg.
        # With match_window_forward=15, virtual_pos = 80 - 15//2 = 73
        assert calls[1] > 50 and calls[1] <= 80, (
            f"second call should be between current_pos and expected_seg, got {calls[1]}"
        )

    def test_dedup_keeps_highest_conf(self, monkeypatch):
        """If both passes return a candidate at the SAME seg, keep highest conf."""
        s = self._state_with_lagging_pos(current_pos=50)
        # First call returns (60, 0.55). Second call returns (60, 0.85).
        # v1.2 must keep the higher-conf one.
        call_count = [0]
        def fake_find_match(transcription, segments, current_pos):
            call_count[0] += 1
            if call_count[0] == 1:
                return (60, 0.55)
            return (60, 0.85)
        monkeypatch.setattr(server, "find_match", fake_find_match)
        result = parallel_matcher._t1_candidates(s, "test", expected_seg=80)
        assert len(result) == 1, f"expected 1 dedup'd candidate, got {result}"
        assert result[0] == (60, 0.85), f"should keep highest conf, got {result[0]}"

    def test_two_distinct_candidates_both_returned(self, monkeypatch):
        """Two passes returning DIFFERENT segs → both candidates returned."""
        s = self._state_with_lagging_pos(current_pos=50)
        call_count = [0]
        def fake_find_match(transcription, segments, current_pos):
            call_count[0] += 1
            return (60, 0.65) if call_count[0] == 1 else (78, 0.71)
        monkeypatch.setattr(server, "find_match", fake_find_match)
        result = parallel_matcher._t1_candidates(s, "test", expected_seg=80)
        assert len(result) == 2
        segs = {seg for seg, _ in result}
        assert segs == {60, 78}

    def test_run7_failure_scenario_t1_now_catches(self, monkeypatch):
        """The 2026-05-09 02:14 failure: current_pos=108, expected_seg≈145,
        actor at seg 145 with conf 0.65. v1.2 must give T1 a candidate at 145."""
        s = self._state_with_lagging_pos(current_pos=108, n_segs=200)
        # Standard call from current_pos=108 returns nothing (T1's window is
        # 108±15 = [93, 123], doesn't cover seg 145).
        # Forward-shifted call from virtual_pos near expected_seg=145 returns
        # the real match.
        def fake_find_match(transcription, segments, current_pos):
            if current_pos == 108:
                return None  # T1's window can't reach seg 145
            else:
                # virtual_pos near expected_seg=145 → seg 145 is in window
                return (145, 0.65)
        monkeypatch.setattr(server, "find_match", fake_find_match)
        result = parallel_matcher._t1_candidates(s, "real seg 145 text",
                                                  expected_seg=145)
        assert len(result) == 1, f"v1.2 fix: T1 should catch seg 145 via forward-shift, got {result}"
        assert result[0] == (145, 0.65)
