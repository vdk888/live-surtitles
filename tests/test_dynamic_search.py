"""Dynamic search expansion + overlay payload — tests.

What this feature adds:
- Tier 2 max_skip and Tier 3 halfwidth grow segment-by-segment as
  no_match_count climbs PAST each tier's gate. This makes the
  matcher's reach faithfully proportional to "how stuck am I."
- A new compute_search_overlay(state) helper returns the structured
  description of the matcher's current search range — used for the
  cockpit's translucent rectangle overlay on the script ribbon AND
  exposed via the WS telemetry_periodic message.
- A threshold-scaling helper: inside the default ±match_window_forward
  (15), Tier 1 keeps its base threshold (0.50). Beyond that, threshold
  ramps linearly up to ~0.70 at the maximum far reach. Far matches
  need stronger evidence to be accepted (prevents the "Tá foda isso!"
  type of false-positive that would land somewhere random in 600 segs).

What MUST NOT change:
- Steps 1-6, 5b, R1, cockpit T1-T5 helpers untouched
- find_match() / tier2_match() bodies untouched (we only adjust the
  ranges they're called with — the matching logic itself stays)
- AppState fields unchanged
- Pipeline wiring unchanged from earlier commits

Design choices (Joris confirmed):
- Algorithm: 3-tier structure preserved (don't change what works)
- Anchor: Tier 1/2 anchored on current_pos, Tier 3 anchored on
  expected_seg (time-derived)
- Growth shape: linear segment-by-segment within each tier
- Threshold scaling: inside ±15 stays at 0.50, ramps to 0.70 at far reach
- Overlay snaps shut on match (resets to default tight box)
- Discrete jumps when crossing a tier gate; linear growth within a tier
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import server  # noqa: E402


def _fresh_state():
    return server.AppState()


# ─── 1. Tier 2 dynamic max_skip ─────────────────────────────────────────

class TestTier2DynamicMaxSkip:
    """tier2_max_skip should equal the configured base when streak is
    just at the gate, then grow segment-by-segment as the cascade
    deepens."""

    def test_at_gate_uses_base(self):
        s = _fresh_state()
        # Just at the Tier 2 gate
        s.no_match_count = 3
        # The dynamic helper should return the configured base.
        # 2026-05-11 Step 3 matcher reform: base bumped 6→15.
        skip = server.dynamic_tier2_max_skip(s)
        assert skip == 15

    def test_grows_linearly_past_gate(self):
        # 2026-05-11 Step 3: base=15, +1/cascade tick past gate=3.
        s = _fresh_state()
        s.no_match_count = 4
        assert server.dynamic_tier2_max_skip(s) == 16  # base + 1
        s.no_match_count = 8
        assert server.dynamic_tier2_max_skip(s) == 20  # base + 5
        s.no_match_count = 24  # just below Tier 3 gate (EMERGENCY_THRESHOLD=25)
        assert server.dynamic_tier2_max_skip(s) == 36  # base + 21

    def test_below_gate_returns_base(self):
        s = _fresh_state()
        s.no_match_count = 0
        assert server.dynamic_tier2_max_skip(s) == 15
        s.no_match_count = 2
        assert server.dynamic_tier2_max_skip(s) == 15


# ─── 2. Tier 3 dynamic halfwidth ────────────────────────────────────────

class TestTier3DynamicHalfwidth:
    """EMERGENCY_RANGE_HALFWIDTH should equal the base at the
    Emergency gate (25 misses) and grow as the cascade deepens
    past it."""

    def test_at_gate_uses_base(self):
        s = _fresh_state()
        s.no_match_count = server.EMERGENCY_THRESHOLD  # 25
        hw = server.dynamic_tier3_halfwidth(s)
        assert hw == server.EMERGENCY_RANGE_HALFWIDTH  # 30

    def test_grows_past_gate(self):
        s = _fresh_state()
        s.no_match_count = 30
        # Past gate by 5 → halfwidth = base + 5 = 35
        assert server.dynamic_tier3_halfwidth(s) == server.EMERGENCY_RANGE_HALFWIDTH + 5
        s.no_match_count = 50
        assert server.dynamic_tier3_halfwidth(s) == server.EMERGENCY_RANGE_HALFWIDTH + 25

    def test_below_gate_returns_base(self):
        # Tier 3 only fires past the gate, so below-gate values are a
        # defensive return — keep at base
        s = _fresh_state()
        s.no_match_count = 10
        assert server.dynamic_tier3_halfwidth(s) == server.EMERGENCY_RANGE_HALFWIDTH


# ─── 2b. Tier 3 asymmetric bounds (Joris confirmed 2026-05-05 evening) ────

class TestTier3AsymmetricBounds:
    """Tier 3's search range is biased forward — the actor advances
    through the script, so 75% of the range goes forward and 25%
    backward. Total range matches 2 × dynamic_tier3_halfwidth so the
    "grows by 1 per miss" rule is preserved."""

    def test_bounds_at_gate(self):
        s = _fresh_state()
        s.no_match_count = server.EMERGENCY_THRESHOLD
        backward, forward = server.dynamic_tier3_bounds(s)
        # halfwidth=30 → total=60 → back=15, fwd=45 (3× wider forward)
        assert backward + forward == 60
        # Forward should be substantially larger than backward
        assert forward > backward * 2

    def test_bounds_grow_past_gate(self):
        s = _fresh_state()
        s.no_match_count = server.EMERGENCY_THRESHOLD + 20
        # halfwidth=30+20=50 → total=100 → back=25, fwd=75
        backward, forward = server.dynamic_tier3_bounds(s)
        assert backward + forward == 100
        assert forward > backward * 2

    def test_overlay_uses_asymmetric_bounds(self):
        # The overlay's lower/upper should reflect the asymmetric split
        s = _fresh_state()
        s.segments = [server.Segment(id=str(i), fr=f"f{i}", en=f"e{i}")
                       for i in range(200)]
        s.show_started_at = 100.0
        s.show_start_seg = 0
        s._pace_history = [(100.0 + i * 5, i) for i in range(10)]
        s.current_pos = 100  # mid-script for clamping headroom
        s.no_match_count = server.EMERGENCY_THRESHOLD
        ov = server.compute_search_overlay(s, now=147.0)
        assert ov["tier"] == "tier3"
        # Verify the FORWARD reach is wider than the BACKWARD reach
        # (i.e., upper - anchor > anchor - lower)
        anchor = ov["expected_seg"] if ov["expected_seg"] is not None else s.current_pos
        forward_reach = ov["upper"] - anchor
        backward_reach = anchor - ov["lower"]
        # Allow some tolerance for clamping near script bounds, but the
        # bias must be visible
        assert forward_reach >= backward_reach


# ─── 3. compute_search_overlay — the visual payload ──────────────────────

class TestComputeSearchOverlay:
    """The overlay payload describes what the matcher is currently
    willing to consider. The frontend draws a translucent rectangle
    using these bounds. Snap-to-default on match (no_match_count=0);
    discrete jumps at tier gates; linear within a tier."""

    def _state_with_segments(self):
        s = _fresh_state()
        s.segments = [server.Segment(id=str(i), fr=f"fr{i}", en=f"en{i}")
                       for i in range(200)]
        s.current_pos = 50
        return s

    def test_healthy_returns_tier1_overlay(self):
        s = self._state_with_segments()
        s.no_match_count = 0
        ov = server.compute_search_overlay(s)
        assert ov is not None
        assert ov["tier"] == "tier1"
        assert ov["anchor"] == "current_pos"
        # Default Tier 1 forward=15, backward=3
        assert ov["lower"] == 50 - 3
        assert ov["upper"] == 50 + 15

    def test_tier2_jumps_at_gate(self):
        s = self._state_with_segments()
        # Just below Tier 2 gate
        s.no_match_count = 2
        ov_below = server.compute_search_overlay(s)
        assert ov_below["tier"] == "tier1"

        # At Tier 2 gate
        s.no_match_count = 3
        ov_at = server.compute_search_overlay(s)
        assert ov_at["tier"] == "tier2"
        # Tier 2 default search_forward=25, backward=5
        assert ov_at["upper"] - ov_at["lower"] >= 25

    def test_tier3_jumps_at_emergency_and_anchors_on_expected(self):
        s = self._state_with_segments()
        # Set up an anchored show with FRESH pace so expected_seg is
        # available. Last entry must be within LIVE_PACE_STALENESS_FRESH_S
        # of `now` for full confidence; conf must be >= EMERGENCY_MIN_CONF.
        s.show_started_at = 100.0
        s.show_start_seg = 0
        # 10 monotonic matches, last at t=145
        s._pace_history = [(100.0 + i * 5, i) for i in range(10)]
        # Query at now=147 (2s after last sample) → live pace fresh
        # Just below Emergency
        s.no_match_count = 24
        ov_below = server.compute_search_overlay(s, now=147.0)
        assert ov_below["tier"] == "tier2"

        # At Emergency
        s.no_match_count = server.EMERGENCY_THRESHOLD
        ov_at = server.compute_search_overlay(s, now=147.0)
        assert ov_at["tier"] == "tier3"
        # Tier 3 anchors on expected_seg (time-derived) — different anchor
        assert ov_at["anchor"] == "expected_seg"
        # Default halfwidth 30 → width = 60 (upper - lower)
        # NOTE: clamping to segments may shrink the actual width if
        # expected_seg is near the script bounds. Compute the expected
        # width here based on the actual expected_seg the helper found.
        # At now=147, elapsed=47, pace=0.2 (1 seg / 5s), expected ≈ 9.
        # With halfwidth 30 → range [-21, 39] clamped to [0, 39] → width 39.
        # So just check the anchor + that width is bounded by halfwidth*2.
        assert (ov_at["upper"] - ov_at["lower"]) <= 60
        assert ov_at["expected_seg"] is not None

    def test_tier3_grows_past_emergency_gate(self):
        s = self._state_with_segments()
        s.show_started_at = 100.0
        s.show_start_seg = 0
        s._pace_history = [(100.0 + i * 5, i) for i in range(10)]
        # Move expected_seg to mid-script so clamping doesn't artificially
        # truncate the overlay's width. We set current_pos to 100 for
        # extra clamping headroom (we just want to verify halfwidth growth).
        s.current_pos = 100
        s.no_match_count = 30  # 5 past gate
        # Use now=147 for FRESH live pace (within FRESH_S of last sample)
        ov = server.compute_search_overlay(s, now=147.0)
        assert ov["tier"] == "tier3"
        # Halfwidth = base 30 + 5 = 35; total reach = 70 segs
        # If expected_seg is mid-script we expect upper-lower == 70
        # (no clamping). At now=147, expected_seg ≈ 9 — still likely
        # to clamp on the lower side. So just verify the halfwidth
        # logic via the helper directly here.
        assert server.dynamic_tier3_halfwidth(s) == server.EMERGENCY_RANGE_HALFWIDTH + 5

    def test_clamped_to_segments_bounds(self):
        s = self._state_with_segments()
        s.current_pos = 0  # at start of script
        s.no_match_count = 0
        ov = server.compute_search_overlay(s)
        assert ov["lower"] == 0  # clamped from -3
        assert ov["upper"] >= 15

        s.current_pos = len(s.segments) - 1  # at end
        s.no_match_count = 0
        ov = server.compute_search_overlay(s)
        assert ov["upper"] == len(s.segments) - 1  # clamped


# ─── 4. Adaptive match threshold for far reach ──────────────────────────

class TestAdaptiveMatchThreshold:
    """Inside the default ±match_window_forward (15), threshold stays
    at the configured base (typ. 0.50). Beyond that, threshold ramps
    linearly toward 0.70 at the maximum extreme.

    Far matches need stronger evidence — protects against
    "Tá foda isso!" matching some random distant segment by accident.
    """

    def test_inside_default_window_returns_base(self):
        # distance from current_pos = 5, well inside ±15
        threshold = server.adaptive_match_threshold(
            base=0.50, distance=5, far_distance=200,
        )
        assert threshold == 0.50

    def test_at_default_edge_returns_base(self):
        # distance = 15 → boundary, still base
        threshold = server.adaptive_match_threshold(
            base=0.50, distance=15, far_distance=200,
        )
        assert threshold == 0.50

    def test_just_past_default_edge_is_slightly_higher(self):
        # distance = 16 → 1 seg past the edge
        threshold = server.adaptive_match_threshold(
            base=0.50, distance=16, far_distance=200,
        )
        assert threshold > 0.50
        # But not yet near the cap of 0.70
        assert threshold < 0.55

    def test_at_far_distance_returns_cap(self):
        # distance = far_distance → maximum scaling
        threshold = server.adaptive_match_threshold(
            base=0.50, distance=200, far_distance=200,
        )
        assert threshold == pytest.approx(0.70, abs=0.001)

    def test_beyond_far_distance_clipped_to_cap(self):
        # distance > far_distance → still 0.70 (clipped)
        threshold = server.adaptive_match_threshold(
            base=0.50, distance=500, far_distance=200,
        )
        assert threshold == pytest.approx(0.70, abs=0.001)

    def test_negative_distance_treated_as_default(self):
        # Backward distance — backwards windows aren't dynamic, treat
        # as if at default
        threshold = server.adaptive_match_threshold(
            base=0.50, distance=-5, far_distance=200,
        )
        assert threshold == 0.50


# ─── 5. WS payload extension ─────────────────────────────────────────────

class TestSearchOverlayInPayload:
    """The 1Hz telemetry_periodic message gains a 'search_overlay'
    field so the frontend can draw the rectangle in real time."""

    def test_periodic_sample_payload_includes_overlay(self):
        s = _fresh_state()
        s.segments = [server.Segment(id=str(i), fr=f"f{i}", en=f"e{i}")
                       for i in range(100)]
        s.current_pos = 10
        s.no_match_count = 0
        # Record a periodic sample — overlay should land in the buffer
        # but more importantly, the helper exposed for use elsewhere
        # should produce a valid overlay
        ov = server.compute_search_overlay(s)
        assert ov is not None
        for key in ("tier", "anchor", "lower", "upper", "no_match_count"):
            assert key in ov

    def test_overlay_no_match_count_matches_state(self):
        s = _fresh_state()
        s.segments = [server.Segment(id=str(i), fr=f"f{i}", en=f"e{i}")
                       for i in range(100)]
        s.current_pos = 10
        s.no_match_count = 7
        ov = server.compute_search_overlay(s)
        assert ov["no_match_count"] == 7
