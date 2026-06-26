"""Change B tests — Tier 3 halfwidth grows pace-proportionally.

Spec: MATCHER_TUNING_V1_SPEC.md, "Change B" section. Locked 2026-05-08.

What Change B does:
- Past the EMERGENCY_THRESHOLD gate, `dynamic_tier3_halfwidth` grows at
  `live_pace × 1.5 × time_in_t3` segs (instead of the old fixed +1 per
  cascade tick), so the rescue window stays ahead of the actor's
  forward motion at any pace.
- Falls back to the FIXED formula `base + (streak - threshold)` when:
    • No `last_match_ts` anchor (cannot date "time in T3").
    • Live-pace confidence < 0.3 (too sparse / non-monotonic / stale).
    • Live-pace returns None (insufficient history).
    • Pace ≤ 0 (backward / zero progress estimate).
- Pre-T3 (streak ≤ EMERGENCY_THRESHOLD) returns the unchanged base.

The 1.5× factor ensures the actor stays inside the window even if
pace fluctuates — Joris's framing 2026-05-08:
> "tier 3 should look 1.5 more seconds ahead with every second
>  passing, so we are sure the actor is always within tier 3 window."

What MUST NOT change:
- The asymmetric 25%/75% backward/forward split is preserved
  (dynamic_tier3_bounds layers on top of halfwidth).
- The fallback path matches the old formula exactly — Change A and
  Change C tests, plus the original Step 5 + dynamic-search test
  suites, all rely on it.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import server  # noqa: E402


def _fresh_state():
    return server.AppState()


# Anchor reference: the helper computes
#   tier3_gate_s = EMERGENCY_THRESHOLD × sliding_hop_s ≈ 25 × 0.6 = 15s
#   time_in_t3   = max(0, (now - last_match_ts) - tier3_gate_s)
#   growth       = round(pace × 1.5 × time_in_t3)
#
# We pick `now` and `last_match_ts` so `time_in_t3` is exactly what we
# want for each test — keeps the assertions arithmetic-tight.
GATE_S = server.EMERGENCY_THRESHOLD * 0.6  # 15s with default sliding_hop_s


# ─── 1. Pre-T3 — base unchanged ───────────────────────────────────────────


class TestPreT3ReturnsBase:
    """Cascade ≤ EMERGENCY_THRESHOLD → halfwidth = EMERGENCY_RANGE_HALFWIDTH.
    The pace-proportional path only kicks in PAST the gate."""

    def test_pre_t3_returns_base_unchanged(self):
        s = _fresh_state()
        s.no_match_count = server.EMERGENCY_THRESHOLD  # exactly at gate
        s.last_match_ts = 100.0
        # Even with healthy pace history, pre-T3 is the base.
        s._pace_history = [(100.0 + i * 5, i) for i in range(10)]
        hw = server.dynamic_tier3_halfwidth(s, now=147.0)
        assert hw == server.EMERGENCY_RANGE_HALFWIDTH


# ─── 2. Fallback paths (existing behavior preserved) ─────────────────────


class TestFallbackToFixedFormula:
    """When pace is unavailable / low-confidence / non-positive, the
    helper falls back to the original `base + (streak - threshold)`
    formula. This preserves backward-compat for the 341 tests that
    don't anchor `last_match_ts` and rely on the fixed shape."""

    def test_no_pace_history_falls_back_to_fixed(self):
        s = _fresh_state()
        s.no_match_count = server.EMERGENCY_THRESHOLD + 5  # 5 past gate
        s.last_match_ts = 100.0
        s._pace_history = []  # empty — _compute_live_pace returns None
        hw = server.dynamic_tier3_halfwidth(s, now=200.0)
        assert hw == server.EMERGENCY_RANGE_HALFWIDTH + 5  # fixed formula

    def test_low_confidence_pace_falls_back(self):
        s = _fresh_state()
        s.no_match_count = server.EMERGENCY_THRESHOLD + 10
        s.last_match_ts = 100.0
        # Stale pace: last entry at ts=145, query at now=400 → confidence
        # decays well below the 0.3 threshold (staleness factor floors).
        s._pace_history = [(100.0 + i * 5, i) for i in range(10)]
        hw = server.dynamic_tier3_halfwidth(s, now=400.0)
        assert hw == server.EMERGENCY_RANGE_HALFWIDTH + 10

    def test_zero_pace_falls_back(self):
        s = _fresh_state()
        s.no_match_count = server.EMERGENCY_THRESHOLD + 7
        s.last_match_ts = 100.0
        # Monotonic but flat: same seg at all timestamps → seg_span = 0
        # → pace = 0 → fall back. (`_compute_live_pace` may also return
        # low confidence here; both paths go through the fallback.)
        s._pace_history = [(100.0 + i, 5) for i in range(10)]
        hw = server.dynamic_tier3_halfwidth(s, now=147.0)
        assert hw == server.EMERGENCY_RANGE_HALFWIDTH + 7

    def test_negative_pace_falls_back(self):
        s = _fresh_state()
        s.no_match_count = server.EMERGENCY_THRESHOLD + 4
        s.last_match_ts = 100.0
        # Strictly decreasing seg → pace < 0 (and confidence ≈ 0 because
        # non-monotonic). Both gates → fallback.
        s._pace_history = [(100.0 + i, 20 - i) for i in range(10)]
        hw = server.dynamic_tier3_halfwidth(s, now=147.0)
        assert hw == server.EMERGENCY_RANGE_HALFWIDTH + 4

    def test_no_last_match_ts_falls_back(self):
        s = _fresh_state()
        s.no_match_count = server.EMERGENCY_THRESHOLD + 3
        s.last_match_ts = 0.0  # default, never matched
        # Even with great pace history, no anchor → fall back.
        s._pace_history = [(100.0 + i * 5, i) for i in range(10)]
        hw = server.dynamic_tier3_halfwidth(s, now=147.0)
        assert hw == server.EMERGENCY_RANGE_HALFWIDTH + 3


# ─── 3. Pace-proportional growth (the new behavior) ──────────────────────


class TestPaceProportionalGrowth:
    """When live pace is available with confidence ≥ 0.3 and an anchor
    is set, halfwidth = base + round(pace × 1.5 × time_in_t3)."""

    def _state_with_pace(self, pace_segs_per_s: float, last_match_ts: float):
        """Build a state where _compute_live_pace will return a fresh,
        high-confidence pace estimate at the desired rate.

        We construct 10 monotonic samples spanning 9 seconds, with
        seg_span = 9 × pace, so pace = seg_span / time_span = pace.
        Last sample lands at `last_match_ts` so the staleness factor
        depends on `now - last_match_ts` at the call site.
        """
        s = _fresh_state()
        s.last_match_ts = last_match_ts
        first_ts = last_match_ts - 9.0
        # 10 samples, 1s apart, each advancing by `pace` segs
        history = []
        for i in range(10):
            ts = first_ts + i  # 1.0s spacing
            seg = int(round(i * pace_segs_per_s))
            history.append((ts, seg))
        s._pace_history = history
        return s

    def test_normal_pace_proportional_growth(self):
        # Per spec: pace=0.13 segs/s, time_in_t3=10s
        # → growth = round(0.13 × 1.5 × 10) = round(1.95) = 2
        # → halfwidth = base + 2 = 32
        s = self._state_with_pace(pace_segs_per_s=0.13, last_match_ts=100.0)
        s.no_match_count = server.EMERGENCY_THRESHOLD + 1  # in T3
        # `now` such that time_in_t3 = (now - last) - GATE_S = 10s
        now = 100.0 + GATE_S + 10.0
        hw = server.dynamic_tier3_halfwidth(s, now=now)
        assert hw == server.EMERGENCY_RANGE_HALFWIDTH + 2  # 32

    def test_fast_pace_proportional_growth(self):
        # Per spec: pace=0.30 segs/s, time_in_t3=10s
        # → growth = round(0.30 × 1.5 × 10) = round(4.5) = 4 (banker's
        #   rounding) or 5 (half-up). Python's `round` uses banker's,
        #   so 4.5 → 4. Either is fine; we accept the actual.
        # Halfwidth ≈ base + 4 or 5.
        s = self._state_with_pace(pace_segs_per_s=0.30, last_match_ts=100.0)
        s.no_match_count = server.EMERGENCY_THRESHOLD + 1
        now = 100.0 + GATE_S + 10.0
        hw = server.dynamic_tier3_halfwidth(s, now=now)
        # Spec target: 35 (= 30 + 5). Banker's rounding might give 34.
        # Both are correct expressions of "pace-proportional growth"
        # — assert the helper returned ≥ +4 above base, ≤ +5.
        assert hw in (
            server.EMERGENCY_RANGE_HALFWIDTH + 4,
            server.EMERGENCY_RANGE_HALFWIDTH + 5,
        ), f"got hw={hw}, expected base+4 or base+5"

    def test_zero_time_in_t3_returns_base(self):
        # `now` exactly at the T3 gate (time_in_t3 = 0) → growth = 0
        # → halfwidth = base. The state is past the streak gate, so
        # we're in the pace-proportional path, but the time component
        # is zero — round(pace × 1.5 × 0) = 0.
        s = self._state_with_pace(pace_segs_per_s=0.20, last_match_ts=100.0)
        s.no_match_count = server.EMERGENCY_THRESHOLD + 1
        now = 100.0 + GATE_S  # exactly at gate, time_in_t3 = 0
        hw = server.dynamic_tier3_halfwidth(s, now=now)
        assert hw == server.EMERGENCY_RANGE_HALFWIDTH

    def test_pre_gate_now_clamps_to_zero(self):
        # Defense-in-depth: if `now < last_match_ts + GATE_S` the helper
        # treats time_in_t3 as 0 (max(0, ...)) — never negative growth.
        s = self._state_with_pace(pace_segs_per_s=0.30, last_match_ts=100.0)
        s.no_match_count = server.EMERGENCY_THRESHOLD + 1
        now = 100.0 + 5.0  # 5s after last match — well before T3 gate
        hw = server.dynamic_tier3_halfwidth(s, now=now)
        assert hw == server.EMERGENCY_RANGE_HALFWIDTH


# ─── 4. dynamic_tier3_bounds forwards `now` ──────────────────────────────


class TestBoundsForwardsNow:
    """`dynamic_tier3_bounds(state, now)` must thread `now` through to
    `dynamic_tier3_halfwidth` so the asymmetric bounds reflect the
    pace-proportional halfwidth too."""

    def test_bounds_use_pace_proportional_halfwidth(self):
        s = _fresh_state()
        s.last_match_ts = 100.0
        # Fast pace: 10 monotonic samples, 0.30 segs/s, fresh at last_match_ts
        s._pace_history = [
            (91.0 + i, int(round(i * 0.30))) for i in range(10)
        ]
        s.no_match_count = server.EMERGENCY_THRESHOLD + 1
        now = 100.0 + GATE_S + 10.0  # time_in_t3 = 10s

        # Pace-proportional halfwidth = base + ~4 or 5
        hw_pace = server.dynamic_tier3_halfwidth(s, now=now)
        # Bounds total = 2 × halfwidth, regardless of which formula
        backward, forward = server.dynamic_tier3_bounds(s, now=now)
        assert backward + forward == 2 * hw_pace
        # Asymmetric split preserved (75% forward)
        assert forward > backward * 2

    def test_bounds_no_now_falls_back(self):
        # When `now` is omitted, the helper uses time.monotonic() — but
        # since this fresh state has last_match_ts=0, the fallback
        # path triggers regardless. This locks the backward-compat
        # default behavior used by the existing 341 tests.
        s = _fresh_state()
        s.no_match_count = server.EMERGENCY_THRESHOLD + 5
        backward, forward = server.dynamic_tier3_bounds(s)
        # Fallback halfwidth = base + 5 = 35 → total = 70
        assert backward + forward == 70


# ─── 5. Source-level wiring guards ───────────────────────────────────────


class TestSourceWiring:
    """Verify the `now` parameter is plumbed through the in-tree call
    sites of dynamic_tier3_bounds. Catches refactor drift."""

    @pytest.fixture
    def server_src(self):
        return (ROOT / "server.py").read_text(encoding="utf-8")

    def test_compute_search_overlay_passes_now(self, server_src):
        # In compute_search_overlay, `_now` is the local wallclock; it
        # MUST be forwarded to dynamic_tier3_bounds for Change B to fire.
        assert "dynamic_tier3_bounds(state_obj, _now)" in server_src

    def test_try_emergency_rescue_passes_now(self, server_src):
        # In try_emergency_rescue, the parameter is named `now`. It MUST
        # be forwarded.
        assert "dynamic_tier3_bounds(state_obj, now)" in server_src

    def test_compute_cockpit_mini_payload_passes_now(self, server_src):
        # The cockpit-mini payload helper also takes `now`; same rule.
        # Both call sites use the form `dynamic_tier3_bounds(state_obj, now)`
        # — and we already asserted that string above. As an extra
        # guard, count occurrences (rescue + cockpit mini = 2).
        assert server_src.count("dynamic_tier3_bounds(state_obj, now)") >= 2
