"""Step 3 — Tier 2 max_skip baseline reform (2026-05-11).

Background:
- Pre-reform: `tier2_max_skip` base = 6, growing +1/cascade tick past the
  T2 gate (`tier2_min_no_match_streak`=3), capped at EMERGENCY_THRESHOLD -
  gate = 22 extra. So base=6 grew to 6+22=28 by miss=25.
- MATCHER_AUDIT_2026-05-10.md row 6: Joris's mental model says T2 should
  reach 15 segs ahead by default — pre-reform value of 6 was too narrow.
- MATCHER_BASELINE_METRICS.md failure mode B: actor walks 7-9 segs forward
  in a 90s gap; T2 with max_skip=6 fires but can't reach.

Step 3 change:
- Bump `tier2_max_skip` BASE from 6 → 15 in config.json.
- Keep growth shape unchanged (+1/cascade tick past gate, capped at
  EMERGENCY_THRESHOLD - gate). New plateau = 15 + 22 = 37 by miss=25.
- Adaptive distance ramp (T2_INSIDE_DISTANCE=5 → far=dyn_max_skip) still
  applies: candidates at distance 6-15 face a partially-ramped acceptance
  bar; far candidates still pay T2_FAR_CAP=0.78. The +58-incident defense
  is preserved.

Test coverage:
- config baseline pin
- dynamic helper at the gate (returns base=15)
- dynamic helper grows correctly past gate (+1/tick)
- dynamic helper caps correctly at Tier 3 boundary
- dynamic helper plateaus past Tier 3 gate (cap holds)
- distance ramp far parameter widens with the new base (regression guard
  against the ramp degenerating when base > T2_INSIDE_DISTANCE)
- compute_search_overlay forward bound reflects new base
"""
import json
from pathlib import Path

import pytest

import server


ROOT = Path(__file__).parent.parent


def _fresh_state():
    return server.AppState()


# ─── 1. config.json baseline ──────────────────────────────────────────

def test_config_tier2_max_skip_is_15():
    """The Step 3 reform value must be persisted in config.json so it
    survives server restarts and matches the operator UI slider's
    initial position."""
    with open(ROOT / "config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    assert cfg["tier2_max_skip"] == 15, (
        "Step 3 reform requires tier2_max_skip=15 in config.json "
        "(was 6 pre-2026-05-11)."
    )


# ─── 2. dynamic_tier2_max_skip — pinned behavior with new base ────────


class TestDynamicTier2MaxSkipStep3:
    """Pin the helper's behavior at the new base=15 baseline. Growth
    shape is unchanged (+1/cascade tick past the gate), capped at
    EMERGENCY_THRESHOLD - gate so T2 plateaus when T3 takes over."""

    def test_at_gate_returns_base_15(self):
        s = _fresh_state()
        s.no_match_count = int(server.CFG.get("tier2_min_no_match_streak", 3))
        assert server.dynamic_tier2_max_skip(s) == 15

    def test_below_gate_returns_base_15(self):
        s = _fresh_state()
        s.no_match_count = 0
        assert server.dynamic_tier2_max_skip(s) == 15
        s.no_match_count = 1
        assert server.dynamic_tier2_max_skip(s) == 15
        s.no_match_count = 2
        assert server.dynamic_tier2_max_skip(s) == 15

    def test_first_tick_past_gate_grows_by_one(self):
        s = _fresh_state()
        gate = int(server.CFG.get("tier2_min_no_match_streak", 3))
        s.no_match_count = gate + 1
        assert server.dynamic_tier2_max_skip(s) == 16

    def test_mid_cascade_growth_is_linear(self):
        s = _fresh_state()
        gate = int(server.CFG.get("tier2_min_no_match_streak", 3))
        # +5 ticks past gate → base + 5
        s.no_match_count = gate + 5
        assert server.dynamic_tier2_max_skip(s) == 20
        # +10 ticks past gate → base + 10
        s.no_match_count = gate + 10
        assert server.dynamic_tier2_max_skip(s) == 25

    def test_caps_at_t3_boundary(self):
        """Growth is capped at EMERGENCY_THRESHOLD - gate = 22 extra
        segs. With base=15, max reach = 15 + 22 = 37 right at the T3
        boundary (no_match_count = EMERGENCY_THRESHOLD = 25)."""
        s = _fresh_state()
        s.no_match_count = server.EMERGENCY_THRESHOLD  # 25
        gate = int(server.CFG.get("tier2_min_no_match_streak", 3))
        cap = server.EMERGENCY_THRESHOLD - gate  # 22
        expected = 15 + cap  # 37
        assert server.dynamic_tier2_max_skip(s) == expected

    def test_past_t3_gate_plateaus(self):
        """Past the T3 gate, T3 owns the far rescue. T2's reach should
        plateau at the cap rather than keep growing."""
        s = _fresh_state()
        gate = int(server.CFG.get("tier2_min_no_match_streak", 3))
        cap = server.EMERGENCY_THRESHOLD - gate
        plateau = 15 + cap
        for streak in (
            server.EMERGENCY_THRESHOLD + 1,
            server.EMERGENCY_THRESHOLD + 10,
            server.EMERGENCY_THRESHOLD + 50,
        ):
            s.no_match_count = streak
            assert server.dynamic_tier2_max_skip(s) == plateau, (
                f"At streak={streak} T2 reach must plateau at {plateau}, "
                f"got {server.dynamic_tier2_max_skip(s)}"
            )

    def test_growth_is_monotonic_non_decreasing(self):
        """Defense-in-depth: T2 reach must never SHRINK as cascade
        deepens. Sweep from 0 to EMERGENCY_THRESHOLD+5 and assert
        monotonicity."""
        s = _fresh_state()
        prev = -1
        for streak in range(0, server.EMERGENCY_THRESHOLD + 6):
            s.no_match_count = streak
            cur = server.dynamic_tier2_max_skip(s)
            assert cur >= prev, (
                f"T2 reach regressed at streak={streak}: prev={prev}, cur={cur}"
            )
            prev = cur


# ─── 3. Distance-ramp interaction (anti-runaway defense) ──────────────


class TestAdaptiveRampWithNewBase:
    """The +58 incident (per PARALLEL_MATCHER_V1_SPEC.md history) was a
    far-jump T2 false-positive. The distance ramp
    (adaptive_tier_threshold with inside=T2_INSIDE_DISTANCE=5,
    far=dyn_max_skip) tightens acceptance for far candidates.

    With base=15, the ramp window is [5, 15] at the gate (was [5, 6]
    pre-reform — almost no ramp room). The wider window means
    candidates at distances 6-14 face a PARTIALLY-ramped threshold
    rather than saturating immediately at T2_FAR_CAP. Verify the ramp
    still:
      - returns base inside T2_INSIDE_DISTANCE
      - saturates at T2_FAR_CAP at distance >= far
      - is monotonically increasing between inside and far
    """

    def test_inside_distance_returns_base(self):
        thr = server.adaptive_tier_threshold(
            base=server.T2_BASE,
            far_cap=server.T2_FAR_CAP,
            distance=server.T2_INSIDE_DISTANCE,
            inside=server.T2_INSIDE_DISTANCE,
            far=15,  # new T2 base at the gate
        )
        assert thr == pytest.approx(server.T2_BASE)

    def test_at_far_saturates(self):
        thr = server.adaptive_tier_threshold(
            base=server.T2_BASE,
            far_cap=server.T2_FAR_CAP,
            distance=15,
            inside=server.T2_INSIDE_DISTANCE,
            far=15,
        )
        assert thr == pytest.approx(server.T2_FAR_CAP)

    def test_mid_range_partially_ramped(self):
        """Distance 10 — halfway between inside=5 and far=15 — should
        sit roughly halfway between T2_BASE and T2_FAR_CAP. Pre-reform
        with far=6, distance=10 would have been out of reach entirely."""
        thr = server.adaptive_tier_threshold(
            base=server.T2_BASE,
            far_cap=server.T2_FAR_CAP,
            distance=10,
            inside=server.T2_INSIDE_DISTANCE,
            far=15,
        )
        expected = server.T2_BASE + 0.5 * (server.T2_FAR_CAP - server.T2_BASE)
        assert thr == pytest.approx(expected, abs=0.01)

    def test_ramp_is_monotonic_in_distance(self):
        """For distances inside..far, threshold must increase
        monotonically — far candidates always face a tighter bar."""
        prev = -1.0
        for d in range(server.T2_INSIDE_DISTANCE, 16):
            thr = server.adaptive_tier_threshold(
                base=server.T2_BASE,
                far_cap=server.T2_FAR_CAP,
                distance=d,
                inside=server.T2_INSIDE_DISTANCE,
                far=15,
            )
            assert thr >= prev - 1e-9, (
                f"Ramp regressed at distance={d}: prev={prev}, thr={thr}"
            )
            prev = thr


# ─── 4. compute_search_overlay propagation ────────────────────────────


def test_search_overlay_t2_forward_bound_uses_new_base():
    """The cockpit's search-overlay payload reads the T2 forward bound
    via dynamic_tier2_max_skip — verify the new base flows through to
    the overlay end-to-end.

    Note: compute_search_overlay caps the visible upper bound at
    `max(max_skip, 25)` since the underlying scan still looks ±25
    forward and filters results past max_skip. At base=15, the
    overlay's upper bound is dominated by the 25-seg scan cap; the
    Step 3 reform's effect becomes visible in the overlay once
    cascade pushes max_skip past 25 (streak >= gate + 10)."""
    s = _fresh_state()

    class _Seg:
        spoken = False

    s.segments = [_Seg() for _ in range(200)]
    s.current_pos = 50

    # At gate: max_skip=15, but overlay caps at max(15, 25)=25.
    s.no_match_count = int(server.CFG.get("tier2_min_no_match_streak", 3))
    overlay = server.compute_search_overlay(s, now=100.0)
    assert overlay is not None
    assert overlay["tier"] == "tier2"
    assert overlay["upper"] == s.current_pos + 25

    # Past gate by 11 ticks: max_skip = 15+11 = 26 > 25, overlay
    # tracks max_skip directly. This is where the new base actually
    # widens the visible search window.
    gate = int(server.CFG.get("tier2_min_no_match_streak", 3))
    s.no_match_count = gate + 11
    expected_reach = server.dynamic_tier2_max_skip(s)
    assert expected_reach == 26
    overlay = server.compute_search_overlay(s, now=100.0)
    assert overlay["upper"] == s.current_pos + 26
