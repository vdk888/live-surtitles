"""Matcher Tuning v1, Change C — adaptive_tier_threshold helper tests.

Spec: MATCHER_TUNING_V1_SPEC.md, "Change C — T2 and T3 distance ramps".

The helper is a generic distance-ramp threshold used by Tier 2 (anchored
on current_pos) and Tier 3 (anchored on expected_seg). Inside the
configured `inside` window it returns `base`; beyond it, the threshold
ramps linearly toward `far_cap` at `far`. Negative distances (backward
of anchor) are treated as 0 — i.e., always use base.

Constants used in these tests are read from server.py so the tests stay
correct when the values are tuned.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import server  # noqa: E402


# ─── Tier 2 ramp ────────────────────────────────────────────────────

class TestTier2Ramp:
    """T2_BASE applies at-anchor; ramps toward T2_FAR_CAP at far edge.
    `inside` is T2_INSIDE_DISTANCE (≈ 5, mirroring tier2_search_back)."""

    def test_t2_at_anchor(self):
        # distance=0 → base (matcher's own segment, no ramp)
        thr = server.adaptive_tier_threshold(
            base=server.T2_BASE,
            far_cap=server.T2_FAR_CAP,
            distance=0,
            inside=server.T2_INSIDE_DISTANCE,
            far=25,
        )
        assert thr == pytest.approx(server.T2_BASE)

    def test_t2_at_far_edge(self):
        # distance >= far → far_cap (saturate)
        thr = server.adaptive_tier_threshold(
            base=server.T2_BASE,
            far_cap=server.T2_FAR_CAP,
            distance=25,
            inside=server.T2_INSIDE_DISTANCE,
            far=25,
        )
        assert thr == pytest.approx(server.T2_FAR_CAP)

    def test_t2_halfway(self):
        # Halfway between inside (5) and far (25) → distance=15 →
        # progress = (15-5)/(25-5) = 0.5 → threshold halfway between
        # base and far_cap.
        inside = server.T2_INSIDE_DISTANCE
        far = 25
        distance = inside + (far - inside) // 2  # = 15 with defaults
        thr = server.adaptive_tier_threshold(
            base=server.T2_BASE,
            far_cap=server.T2_FAR_CAP,
            distance=distance,
            inside=inside,
            far=far,
        )
        progress = (distance - inside) / (far - inside)
        expected = server.T2_BASE + progress * (
            server.T2_FAR_CAP - server.T2_BASE
        )
        assert thr == pytest.approx(expected)


# ─── Tier 3 ramp ────────────────────────────────────────────────────

class TestTier3Ramp:
    """T3_BASE at expected_seg; ramps toward T3_FAR_CAP at scan-window
    edge. `inside` = T3_INSIDE_DISTANCE (≈ 10)."""

    def test_t3_at_expected(self):
        thr = server.adaptive_tier_threshold(
            base=server.T3_BASE,
            far_cap=server.T3_FAR_CAP,
            distance=0,
            inside=server.T3_INSIDE_DISTANCE,
            far=45,
        )
        assert thr == pytest.approx(server.T3_BASE)

    def test_t3_at_far_edge(self):
        # distance >= far → far_cap
        thr = server.adaptive_tier_threshold(
            base=server.T3_BASE,
            far_cap=server.T3_FAR_CAP,
            distance=45,
            inside=server.T3_INSIDE_DISTANCE,
            far=45,
        )
        assert thr == pytest.approx(server.T3_FAR_CAP)

    def test_t3_halfway(self):
        # Halfway between 10 and 50 → distance=30 → progress=0.5
        inside = server.T3_INSIDE_DISTANCE
        far = 50
        distance = inside + (far - inside) // 2  # = 30
        thr = server.adaptive_tier_threshold(
            base=server.T3_BASE,
            far_cap=server.T3_FAR_CAP,
            distance=distance,
            inside=inside,
            far=far,
        )
        progress = (distance - inside) / (far - inside)
        expected = server.T3_BASE + progress * (
            server.T3_FAR_CAP - server.T3_BASE
        )
        assert thr == pytest.approx(expected)


# ─── Edge cases ─────────────────────────────────────────────────────

class TestEdgeCases:
    """Boundary behavior of the helper."""

    def test_inside_window_uses_base(self):
        # Any distance ≤ inside → base, no ramp
        thr = server.adaptive_tier_threshold(
            base=0.65, far_cap=0.78, distance=5, inside=5, far=25,
        )
        assert thr == pytest.approx(0.65)
        # Strictly less than inside also uses base
        thr2 = server.adaptive_tier_threshold(
            base=0.65, far_cap=0.78, distance=3, inside=5, far=25,
        )
        assert thr2 == pytest.approx(0.65)

    def test_negative_distance_uses_base(self):
        # Backward candidates (rare, since the actor advances) treated
        # as at-anchor — they aren't penalised by the ramp. The matcher's
        # own backward-window bound keeps them constrained.
        thr = server.adaptive_tier_threshold(
            base=0.55, far_cap=0.70, distance=-3, inside=10, far=45,
        )
        assert thr == pytest.approx(0.55)
        # Even a large negative distance returns base
        thr2 = server.adaptive_tier_threshold(
            base=0.55, far_cap=0.70, distance=-100, inside=10, far=45,
        )
        assert thr2 == pytest.approx(0.55)

    def test_degenerate_far_le_inside(self):
        # If far ≤ inside the ramp window is empty → return base.
        thr = server.adaptive_tier_threshold(
            base=0.65, far_cap=0.78, distance=10, inside=10, far=10,
        )
        assert thr == pytest.approx(0.65)
        thr2 = server.adaptive_tier_threshold(
            base=0.65, far_cap=0.78, distance=10, inside=20, far=5,
        )
        assert thr2 == pytest.approx(0.65)

    def test_distance_just_past_inside(self):
        # distance = inside + 1 → tiny progress → threshold just above
        # base (NOT a step jump from base to far_cap).
        thr = server.adaptive_tier_threshold(
            base=0.65, far_cap=0.78, distance=6, inside=5, far=25,
        )
        # progress = (6-5)/(25-5) = 1/20 = 0.05 → 0.65 + 0.05 * 0.13 = 0.6565
        assert 0.65 < thr < 0.66

    def test_distance_just_below_far_saturates_at_far(self):
        # Saturation at distance == far (boundary)
        thr = server.adaptive_tier_threshold(
            base=0.65, far_cap=0.78, distance=25, inside=5, far=25,
        )
        assert thr == pytest.approx(0.78)
        # Beyond far also saturates
        thr2 = server.adaptive_tier_threshold(
            base=0.65, far_cap=0.78, distance=100, inside=5, far=25,
        )
        assert thr2 == pytest.approx(0.78)


# ─── Module-level constants are sane ────────────────────────────────

class TestConstants:

    def test_t2_constants_exist(self):
        assert hasattr(server, "T2_BASE")
        assert hasattr(server, "T2_FAR_CAP")
        assert hasattr(server, "T2_INSIDE_DISTANCE")

    def test_t3_constants_exist(self):
        assert hasattr(server, "T3_BASE")
        assert hasattr(server, "T3_FAR_CAP")
        assert hasattr(server, "T3_INSIDE_DISTANCE")

    def test_t2_base_below_far_cap(self):
        # The whole point of the ramp is far ≥ base
        assert server.T2_BASE < server.T2_FAR_CAP

    def test_t3_base_below_far_cap(self):
        assert server.T3_BASE < server.T3_FAR_CAP

    def test_t3_base_equals_emergency_match_threshold(self):
        # Spec invariant — Change C does not change the at-anchor T3
        # demand, only adds a far_cap. T3_BASE must therefore equal
        # EMERGENCY_MATCH_THRESHOLD so the rescue-scan floor (passed to
        # tier2_match_in_range) stays consistent with the historical
        # constant other call sites still reference.
        assert server.T3_BASE == server.EMERGENCY_MATCH_THRESHOLD

    def test_t2_inside_distance_is_reasonable(self):
        # Mirror tier2_search_back ≈ 5; allow some flexibility but
        # disallow degenerate values.
        assert 1 <= server.T2_INSIDE_DISTANCE <= 25

    def test_t3_inside_distance_is_reasonable(self):
        # ≈ 10 per spec. Allow 5..30; outside that range is suspicious.
        assert 5 <= server.T3_INSIDE_DISTANCE <= 30

    def test_t2_far_cap_is_at_or_above_old_flat(self):
        # OLD T2 was flat 0.72 (emb_tier2.TIER2_THRESHOLD). The Change C
        # far_cap must be >= 0.72 — far candidates should not be EASIER
        # to admit than they were before.
        import embeddings as emb_tier2  # noqa: E402
        assert server.T2_FAR_CAP >= emb_tier2.TIER2_THRESHOLD - 1e-9
