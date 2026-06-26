"""Cockpit Mini v1 + v2 — backend payload helper tests.

v1 adds the pure helper `compute_cockpit_mini_payload(state, now)` that
returns the snapshot fields the new `/cockpit-mini` page needs on every
WS broadcast tick. v2 extends it with forecast primitives that let the
client extrapolate "what will min_confidence_now and forward_reach_now
be N seconds from now if no match arrives?" — the operator sees the
visual cliff before it lands. Spec: `COCKPIT_MINI_V1_SPEC.md` (the v1
"Backend changes" section, plus the v2 "Forecast Extrapolation" tail).

Returned dict (per spec):
  ts                 — monotonic timestamp passed in
  min_confidence_now — FLOOR threshold for the current tier
                       T1: CFG["match_threshold"]
                       T2: T2_BASE (Change C — at-anchor floor; far
                           candidates pay the distance ramp)
                       T3: T3_BASE (Change C — == EMERGENCY_MATCH_THRESHOLD
                           by design; far candidates pay the ramp)
  forward_reach_now  — segments ahead of the active anchor that the
                       matcher is currently scanning
                       T1: CFG["match_window_forward"]
                       T2: dynamic_tier2_max_skip(state)
                       T3: forward bound from dynamic_tier3_bounds(state)
  tier               — "tier1" | "tier2" | "tier3"
  current_seg        — state.current_pos
  expected_seg       — from _compute_expected_for_broadcast (live/empirical
                       pace projection, works at ALL tiers once anchored);
                       falls back to compute_search_overlay; None pre-anchor
  matched_recently   — True if last_match_ts is within sliding_window_s
                       of now (~1.5s — the ASR tick cadence)
  seconds_since_last_match
                     — float seconds elapsed since last successful match,
                       or None pre-anchor (last_match_ts == 0). Used by
                       the /operator page's GOTO widget timer
                       (OPERATOR_PORT_V1_SPEC.md). Lagging signal that
                       complements the live tier indicator.
  no_match_count     — v2: current cascade depth (state.no_match_count)
  tier2_gate         — v2: CFG["tier2_min_no_match_streak"] (T1→T2 boundary)
  tier3_gate         — v2: EMERGENCY_THRESHOLD constant (T2→T3 boundary)
  tick_estimate_s    — v2: estimated seconds per cascade tick — rolling
                       median of recent no_match increment intervals,
                       bounded by sliding_hop_s as a floor, falls back
                       to the floor when fewer than 3 ticks observed

What MUST NOT change:
- _compute_expected_for_broadcast still returns the same fields it always
  did (regression test: see TestOperatorBroadcastUnchanged below).
- compute_search_overlay untouched.
- The helper does NOT mutate state (purity test).
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import server  # noqa: E402
import embeddings as emb_tier2  # noqa: E402


def _fresh_state():
    return server.AppState()


def _seed_segments(s, n=200):
    s.segments = [
        server.Segment(id=str(i), fr=f"seg {i}", en=f"en {i}")
        for i in range(n)
    ]


# ─── 1. compute_cockpit_mini_payload — basic shape ──────────────────────

class TestCockpitMiniPayloadShape:
    """The payload must contain the keys named in the spec, in shapes the
    frontend expects."""

    def test_returns_dict_with_required_keys(self):
        s = _fresh_state()
        _seed_segments(s)
        payload = server.compute_cockpit_mini_payload(s, now=100.0)
        assert isinstance(payload, dict)
        for key in (
            # v1 fields
            "ts",
            "min_confidence_now",
            "forward_reach_now",
            "tier",
            "current_seg",
            "expected_seg",
            "matched_recently",
            "seconds_since_last_match",
            # v2 forecast primitives
            "no_match_count",
            "tier2_gate",
            "tier3_gate",
            "tick_estimate_s",
        ):
            assert key in payload, f"Missing key in cockpit_mini payload: {key}"

    def test_payload_is_json_serializable(self):
        s = _fresh_state()
        _seed_segments(s)
        s.show_started_at = 100.0
        s.show_start_seg = 0
        s._pace_history = [(100.0 + i * 5, i) for i in range(10)]
        payload = server.compute_cockpit_mini_payload(s, now=147.0)
        # Must not raise
        encoded = json.dumps(payload)
        assert isinstance(encoded, str)

    def test_ts_matches_input_now(self):
        s = _fresh_state()
        _seed_segments(s)
        payload = server.compute_cockpit_mini_payload(s, now=123.456)
        assert payload["ts"] == 123.456

    def test_current_seg_matches_state_current_pos(self):
        s = _fresh_state()
        _seed_segments(s)
        s.current_pos = 42
        payload = server.compute_cockpit_mini_payload(s, now=100.0)
        assert payload["current_seg"] == 42


# ─── 2. min_confidence_now — FLOOR per tier ─────────────────────────────

class TestMinConfidenceFloorPerTier:
    """min_confidence_now is the FLOOR threshold for the current tier (per
    spec). It does NOT include the per-candidate adaptive ramp."""

    def test_tier1_returns_cfg_match_threshold(self):
        s = _fresh_state()
        _seed_segments(s)
        s.no_match_count = 0  # below tier2 gate → Tier 1
        payload = server.compute_cockpit_mini_payload(s, now=100.0)
        assert payload["tier"] == "tier1"
        assert payload["min_confidence_now"] == pytest.approx(
            float(server.CFG.get("match_threshold", 0.50))
        )

    def test_tier2_returns_t2_base(self):
        # Change C (2026-05-08): the Tier 2 floor reported to the
        # cockpit is T2_BASE — the AT-ANCHOR threshold. Far candidates
        # pay the distance ramp (toward T2_FAR_CAP), but the FLOOR — the
        # minimum demand any candidate could be held to — is the base.
        # Was emb_tier2.TIER2_THRESHOLD (0.72, the OLD flat threshold).
        #
        # Cascade decay (2026-05-11): the cockpit now reports the
        # cascade-adjusted floor (temporal_decay_floor(T2_BASE, streak)).
        # At the gate (cascade=3) the decayed value is 0.5425 (4/20 of
        # the way from 0.55 toward 0.50). Flag-OFF behavior is pinned
        # in test_tier2_returns_t2_base_with_decay_disabled below.
        s = _fresh_state()
        _seed_segments(s)
        # Tier 2 gate is tier2_min_no_match_streak (default 3); streak in
        # [gate, EMERGENCY_THRESHOLD) → Tier 2.
        gate = int(server.CFG.get("tier2_min_no_match_streak", 3))
        s.no_match_count = gate  # exactly at the gate → Tier 2
        payload = server.compute_cockpit_mini_payload(s, now=100.0)
        assert payload["tier"] == "tier2"
        expected_floor = server.temporal_decay_floor(server.T2_BASE, gate)
        assert payload["min_confidence_now"] == pytest.approx(expected_floor)

    def test_tier2_returns_t2_base_with_decay_disabled(self, monkeypatch):
        """A/B safety: with tier_threshold_decay_enabled=False the floor
        falls back to the flat T2_BASE (pre-2026-05-11 behavior)."""
        monkeypatch.setitem(
            server.CFG, "tier_threshold_decay_enabled", False
        )
        s = _fresh_state()
        _seed_segments(s)
        gate = int(server.CFG.get("tier2_min_no_match_streak", 3))
        s.no_match_count = gate
        payload = server.compute_cockpit_mini_payload(s, now=100.0)
        assert payload["tier"] == "tier2"
        assert payload["min_confidence_now"] == pytest.approx(server.T2_BASE)

    def test_tier3_returns_t3_base(self):
        # Change C (2026-05-08): floor = T3_BASE (the at-anchor demand;
        # far candidates pay the distance ramp toward T3_FAR_CAP).
        # T3_BASE == EMERGENCY_MATCH_THRESHOLD by design — Change C only
        # tightens the FAR end, not the at-anchor demand.
        #
        # Cascade decay (2026-05-11): T3 only fires past
        # EMERGENCY_THRESHOLD (25), which is already > decay_full (20) —
        # the cockpit floor at this depth is fully saturated at
        # soft_floor (0.50). Flag-OFF behavior is pinned in
        # test_tier3_returns_t3_base_with_decay_disabled.
        s = _fresh_state()
        _seed_segments(s)
        s.no_match_count = server.EMERGENCY_THRESHOLD  # at the gate → Tier 3
        payload = server.compute_cockpit_mini_payload(s, now=100.0)
        assert payload["tier"] == "tier3"
        expected_floor = server.temporal_decay_floor(
            server.T3_BASE, server.EMERGENCY_THRESHOLD
        )
        assert payload["min_confidence_now"] == pytest.approx(expected_floor)

    def test_tier3_returns_t3_base_with_decay_disabled(self, monkeypatch):
        """A/B safety: with tier_threshold_decay_enabled=False the floor
        falls back to the flat T3_BASE (pre-2026-05-11 behavior)."""
        monkeypatch.setitem(
            server.CFG, "tier_threshold_decay_enabled", False
        )
        s = _fresh_state()
        _seed_segments(s)
        s.no_match_count = server.EMERGENCY_THRESHOLD
        payload = server.compute_cockpit_mini_payload(s, now=100.0)
        assert payload["tier"] == "tier3"
        assert payload["min_confidence_now"] == pytest.approx(server.T3_BASE)


# ─── 3. forward_reach_now — width per tier ──────────────────────────────

class TestForwardReachPerTier:
    """forward_reach_now is the number of segments ahead of the active
    anchor that the matcher is currently scanning."""

    def test_tier1_uses_match_window_forward(self):
        s = _fresh_state()
        _seed_segments(s)
        s.no_match_count = 0
        payload = server.compute_cockpit_mini_payload(s, now=100.0)
        assert payload["tier"] == "tier1"
        expected = int(server.CFG.get("match_window_forward", 15))
        assert payload["forward_reach_now"] == expected

    def test_tier2_uses_dynamic_tier2_max_skip(self):
        s = _fresh_state()
        _seed_segments(s)
        gate = int(server.CFG.get("tier2_min_no_match_streak", 3))
        # Pick a streak that's clearly in the Tier 2 region but well
        # below the Tier 3 gate.
        s.no_match_count = gate + 5
        payload = server.compute_cockpit_mini_payload(s, now=100.0)
        assert payload["tier"] == "tier2"
        expected = server.dynamic_tier2_max_skip(s)
        assert payload["forward_reach_now"] == expected

    def test_tier3_uses_dynamic_tier3_forward_bound(self):
        s = _fresh_state()
        _seed_segments(s)
        s.no_match_count = server.EMERGENCY_THRESHOLD + 2
        # Provide an anchor so Tier 3's overlay gets a clean expected_seg
        s.show_started_at = 100.0
        s.show_start_seg = 0
        s._pace_history = [(100.0 + i * 5, i) for i in range(10)]
        payload = server.compute_cockpit_mini_payload(s, now=147.0)
        assert payload["tier"] == "tier3"
        _, forward = server.dynamic_tier3_bounds(s)
        assert payload["forward_reach_now"] == forward


# ─── 4. expected_seg — pace projection at all tiers ─────────────────────

class TestExpectedSeg:
    """expected_seg must be populated at ALL tiers (T1/T2/T3) once a match
    has anchored — Joris 2026-05-08: GOTO is an operator override,
    "where SHOULD we be?", which is computable from pace at all times,
    not only when T3 rescue is active.

    Resolution order:
    1. _compute_expected_for_broadcast — pace-based, works at all tiers
    2. compute_search_overlay — only T3 sets this, but a fallback
    3. None — only when there's no anchor (pre-show / pre-first-match)
    """

    def test_expected_seg_none_without_any_anchor(self):
        """Pre-show: no match has happened, no projection anchor either.
        GOTO should be greyed out in the frontend; we return None."""
        s = _fresh_state()
        _seed_segments(s)
        # No show anchor, no projection anchor — neither helper can
        # ground a projection. expected_seg must be None.
        assert s.show_started_at is None
        assert s._projection_anchor_at is None
        payload = server.compute_cockpit_mini_payload(s, now=100.0)
        assert payload["expected_seg"] is None

    def test_expected_seg_populated_in_tier1_with_anchor(self):
        """Tier 1 (streak=0) MUST populate expected_seg from pace
        projection. The pre-fix behavior returned None here, which would
        leave the GOTO button useless during normal operation. THIS is
        the Joris 2026-05-08 fix."""
        s = _fresh_state()
        _seed_segments(s)
        # Healthy Tier 1: show anchor + projection anchor + pace history
        s.show_started_at = 100.0
        s.show_start_seg = 0
        s._projection_anchor_at = 145.0
        s._projection_anchor_seg = 9
        s._pace_history = [(100.0 + i * 5, i) for i in range(10)]
        s.no_match_count = 0
        # Sanity: this is Tier 1
        payload = server.compute_cockpit_mini_payload(s, now=147.0)
        assert payload["tier"] == "tier1"
        # AND expected_seg is populated (from the broadcast helper's pace projection)
        assert payload["expected_seg"] is not None, (
            "expected_seg must be populated at Tier 1 once anchored — "
            "the GOTO button reads this. Returning None here breaks the "
            "operator's override during normal show operation."
        )
        # Same value the existing /operator page would show
        bcast = server._compute_expected_for_broadcast(s, now=147.0)
        assert bcast is not None
        assert payload["expected_seg"] == bcast["expected_seg"]

    def test_expected_seg_populated_in_tier2_with_anchor(self):
        """Tier 2 must also populate expected_seg — same pace projection."""
        s = _fresh_state()
        _seed_segments(s)
        s.show_started_at = 100.0
        s.show_start_seg = 0
        s._projection_anchor_at = 145.0
        s._projection_anchor_seg = 9
        s._pace_history = [(100.0 + i * 5, i) for i in range(10)]
        # Streak in T2 territory but below T3 gate
        s.no_match_count = 5
        payload = server.compute_cockpit_mini_payload(s, now=147.0)
        assert payload["tier"] == "tier2"
        assert payload["expected_seg"] is not None
        bcast = server._compute_expected_for_broadcast(s, now=147.0)
        assert bcast is not None
        assert payload["expected_seg"] == bcast["expected_seg"]

    def test_expected_seg_in_tier3_uses_broadcast_helper(self):
        """In Tier 3, the broadcast helper is the source of truth (pace-
        projected). Falls back to overlay if broadcast helper is None."""
        s = _fresh_state()
        _seed_segments(s)
        s.show_started_at = 100.0
        s.show_start_seg = 0
        s._projection_anchor_at = 145.0
        s._projection_anchor_seg = 9
        s._pace_history = [(100.0 + i * 5, i) for i in range(10)]
        s.no_match_count = server.EMERGENCY_THRESHOLD + 1
        payload = server.compute_cockpit_mini_payload(s, now=147.0)
        bcast = server._compute_expected_for_broadcast(s, now=147.0)
        assert payload["tier"] == "tier3"
        # In T3 with anchor, broadcast helper returns expected_seg → use it
        assert bcast is not None and bcast.get("expected_seg") is not None
        assert payload["expected_seg"] == bcast["expected_seg"]


# ─── 5. matched_recently — recency window ───────────────────────────────

class TestMatchedRecently:
    """matched_recently is True if state.last_match_ts is within
    `sliding_window_s` (~1.5s, the ASR tick cadence) of `now`.
    Joris's call 2026-05-08: tight window, not the looser chunk
    window — so match dots ping for the actual heartbeat cadence."""

    def test_false_when_never_matched(self):
        s = _fresh_state()
        _seed_segments(s)
        # last_match_ts default is 0.0 (never matched). With a real `now`
        # of 100.0, the gap is huge → matched_recently is False.
        s.last_match_ts = 0.0
        payload = server.compute_cockpit_mini_payload(s, now=100.0)
        assert payload["matched_recently"] is False

    def test_true_when_match_just_happened(self):
        s = _fresh_state()
        _seed_segments(s)
        s.last_match_ts = 99.5
        # 0.5s ago → well within sliding_window_s (1.5s default)
        payload = server.compute_cockpit_mini_payload(s, now=100.0)
        assert payload["matched_recently"] is True

    def test_false_when_match_was_long_ago(self):
        s = _fresh_state()
        _seed_segments(s)
        s.last_match_ts = 50.0  # 50s ago → way beyond any window
        payload = server.compute_cockpit_mini_payload(s, now=100.0)
        assert payload["matched_recently"] is False

    def test_false_just_past_sliding_window(self):
        """Boundary: 2s after match is OUTSIDE sliding_window_s.
        Uses CFG['sliding_window_s'] dynamically so the test stays
        correct regardless of config tuning. Critically: 2s should be
        past the window even at the higher 1.5s default fallback —
        ensures we're using sliding_window_s, NOT chunk_duration_s (4s)."""
        s = _fresh_state()
        _seed_segments(s)
        # 2s is past the sliding window (1.2 default in config.json,
        # 1.5 fallback in helper) but well WITHIN chunk_duration_s (4s).
        # If matched_recently came back True here, we'd be using the
        # wrong window.
        s.last_match_ts = 98.0
        payload = server.compute_cockpit_mini_payload(s, now=100.0)
        assert payload["matched_recently"] is False, (
            "matched_recently should reflect sliding_window_s (~1.5s), "
            "not chunk_duration_s (4s). 2s gap should NOT count as recent."
        )

    def test_true_just_inside_sliding_window(self):
        """Boundary: half the sliding window after match is INSIDE."""
        s = _fresh_state()
        _seed_segments(s)
        # Use CFG to know the actual configured window — robust to tuning.
        sliding = float(server.CFG.get("sliding_window_s", 1.5))
        s.last_match_ts = 100.0 - (sliding * 0.5)   # halfway → clearly inside
        payload = server.compute_cockpit_mini_payload(s, now=100.0)
        assert payload["matched_recently"] is True


# ─── 5b. seconds_since_last_match — operator-widget timer field ─────────

class TestSecondsSinceLastMatch:
    """seconds_since_last_match is a wallclock delta consumed by the
    /operator page's GOTO widget (OPERATOR_PORT_V1_SPEC.md). It must
    be present on every payload, None when there is no anchor yet
    (last_match_ts == 0.0), and a positive float when an anchor
    exists. Distinct from matched_recently (which is a bool with a
    tight ~1.5s window) — this is a numeric timer the UI uses to
    color-code stress (>5s amber, >20s red)."""

    def test_field_present_on_every_payload(self):
        s = _fresh_state()
        _seed_segments(s)
        payload = server.compute_cockpit_mini_payload(s, now=100.0)
        assert "seconds_since_last_match" in payload, (
            "seconds_since_last_match must be present on every payload, "
            "even pre-anchor (will be None there)."
        )

    def test_none_when_last_match_ts_is_zero(self):
        s = _fresh_state()
        _seed_segments(s)
        # Pre-anchor: never matched. Default last_match_ts == 0.0 from
        # AppState dataclass.
        s.last_match_ts = 0.0
        payload = server.compute_cockpit_mini_payload(s, now=100.0)
        assert payload["seconds_since_last_match"] is None, (
            "Pre-anchor (last_match_ts==0), seconds_since_last_match "
            "must be None — the UI greys the timer in this state."
        )

    def test_value_correct_when_match_anchor_set(self):
        s = _fresh_state()
        _seed_segments(s)
        # Match happened 7.25s ago.
        s.last_match_ts = 92.75
        payload = server.compute_cockpit_mini_payload(s, now=100.0)
        assert payload["seconds_since_last_match"] is not None
        assert isinstance(payload["seconds_since_last_match"], float)
        assert payload["seconds_since_last_match"] == pytest.approx(7.25, abs=1e-9)


# ─── 6. Purity — no state mutation ──────────────────────────────────────

class TestPurity:
    """compute_cockpit_mini_payload runs every broadcast tick. It MUST
    NOT mutate state — same contract as _compute_expected_for_broadcast."""

    def test_does_not_mutate_no_match_count(self):
        s = _fresh_state()
        _seed_segments(s)
        s.no_match_count = 7
        server.compute_cockpit_mini_payload(s, now=100.0)
        assert s.no_match_count == 7

    def test_does_not_mutate_current_pos(self):
        s = _fresh_state()
        _seed_segments(s)
        s.current_pos = 12
        server.compute_cockpit_mini_payload(s, now=100.0)
        assert s.current_pos == 12

    def test_does_not_mutate_last_match_ts(self):
        s = _fresh_state()
        _seed_segments(s)
        s.last_match_ts = 99.0
        server.compute_cockpit_mini_payload(s, now=100.0)
        assert s.last_match_ts == 99.0


# ─── 7. Operator broadcast regression ───────────────────────────────────

class TestOperatorBroadcastUnchanged:
    """The existing operator broadcast (type='expected') must continue to
    expose all the fields it did before this step. The cockpit_mini
    fields are merged INTO that broadcast, not at the cost of existing
    fields. See `_compute_expected_for_broadcast` in server.py and the
    Step 6 test for the canonical operator-payload contract."""

    def _expected_payload(self, now=147.0):
        s = _fresh_state()
        _seed_segments(s)
        s.show_started_at = 100.0
        s.show_start_seg = 0
        s._pace_history = [(100.0 + i * 5, i) for i in range(10)]
        s._emergency_rescue_count = 2
        s._last_emergency_rescue_at = 130.0
        return server._compute_expected_for_broadcast(s, now=now)

    def test_existing_fields_still_present(self):
        ep = self._expected_payload()
        assert ep is not None
        # All Step 6 contract fields:
        for key in ("expected_seg", "pace_source", "confidence",
                    "rescue_count", "last_rescue_age_s"):
            assert key in ep, f"Operator broadcast lost field: {key}"

    def test_broadcast_message_includes_cockpit_mini_fields(self):
        # The main loop merges _compute_expected_for_broadcast output into
        # a `{"type": "expected", **payload}` message. It must also merge
        # the cockpit_mini fields so the new page can read them off the
        # same broadcast. We verify by reading server.py source for the
        # wiring (mirrors test_step6_operator_ui's source-level checks).
        server_src = (ROOT / "server.py").read_text(encoding="utf-8")
        assert "compute_cockpit_mini_payload" in server_src, (
            "server.py must define and call compute_cockpit_mini_payload"
        )
        # And the function must be defined (not just referenced)
        assert "def compute_cockpit_mini_payload" in server_src


# ─── 8. v2 — _no_match_tick_history field on AppState ───────────────────

class TestNoMatchTickHistoryField:
    """v2 introduces ONE new AppState field: `_no_match_tick_history` —
    a bounded list of monotonic timestamps recording when the matcher
    bumped no_match_count. Used by `_compute_tick_estimate_s` to
    estimate cascade tick cadence for the client-side forecast.

    Constraints:
      - Fresh state initialises it to an empty list (not None).
      - The producer helper trims to NO_MATCH_TICK_HISTORY_CAP.
    """

    def test_field_exists_and_is_empty_list_on_fresh_state(self):
        s = _fresh_state()
        assert hasattr(s, "_no_match_tick_history"), (
            "AppState must declare a `_no_match_tick_history` field for "
            "the v2 cockpit-mini forecast extrapolation."
        )
        assert isinstance(s._no_match_tick_history, list)
        assert s._no_match_tick_history == []

    def test_record_helper_appends_and_trims_to_cap(self):
        s = _fresh_state()
        cap = server.NO_MATCH_TICK_HISTORY_CAP
        # Push 2× the cap; helper must trim to exactly the cap size.
        for i in range(cap * 2):
            server._record_no_match_tick(s, ts=float(i))
        assert len(s._no_match_tick_history) == cap, (
            f"Expected helper to trim to {cap} entries, got "
            f"{len(s._no_match_tick_history)}"
        )
        # The kept slice should be the most recent entries.
        assert s._no_match_tick_history[0] == float(cap)
        assert s._no_match_tick_history[-1] == float(cap * 2 - 1)


# ─── 9. v2 — _compute_tick_estimate_s pure helper ───────────────────────

class TestComputeTickEstimateS:
    """`_compute_tick_estimate_s(state, now)` returns the rolling median
    of intervals between consecutive no_match increments, bounded by
    `sliding_hop_s` as a floor. Falls back to the floor when fewer than
    3 ticks have been observed (need ≥3 entries for ≥2 intervals).
    Spec: COCKPIT_MINI_V1_SPEC.md (v2 section)."""

    def _floor(self):
        return float(server.CFG.get("sliding_hop_s", 0.6))

    def test_returns_floor_when_history_empty(self):
        s = _fresh_state()
        assert s._no_match_tick_history == []
        est = server._compute_tick_estimate_s(s, now=100.0)
        assert est == pytest.approx(self._floor())

    def test_returns_floor_when_history_has_one_entry(self):
        s = _fresh_state()
        s._no_match_tick_history = [50.0]
        est = server._compute_tick_estimate_s(s, now=100.0)
        assert est == pytest.approx(self._floor())

    def test_returns_floor_when_history_has_two_entries(self):
        # Need at least 3 entries (2 intervals) for the median path.
        s = _fresh_state()
        s._no_match_tick_history = [50.0, 51.0]
        est = server._compute_tick_estimate_s(s, now=100.0)
        assert est == pytest.approx(self._floor())

    def test_returns_median_interval_when_enough_data(self):
        s = _fresh_state()
        # 5 ticks evenly spaced at 2.0s — well above the floor.
        s._no_match_tick_history = [10.0, 12.0, 14.0, 16.0, 18.0]
        est = server._compute_tick_estimate_s(s, now=20.0)
        # Median of [2.0, 2.0, 2.0, 2.0] = 2.0 (well above floor)
        assert est == pytest.approx(2.0)

    def test_bounded_by_floor_when_median_below(self):
        s = _fresh_state()
        floor = self._floor()
        # Tight cluster — intervals of 0.1s, well below the floor.
        s._no_match_tick_history = [10.0, 10.1, 10.2, 10.3, 10.4]
        est = server._compute_tick_estimate_s(s, now=20.0)
        # Median of [0.1, 0.1, 0.1, 0.1] = 0.1, but floor wins.
        assert est == pytest.approx(floor)

    def test_pure_helper_does_not_mutate_state(self):
        s = _fresh_state()
        s._no_match_tick_history = [10.0, 12.0, 14.0]
        before = list(s._no_match_tick_history)
        server._compute_tick_estimate_s(s, now=100.0)
        assert s._no_match_tick_history == before


# ─── 10. v2 — payload exposes forecast primitives ───────────────────────

class TestCockpitMiniPayloadV2Fields:
    """The v2 payload must include the four forecast-primitive fields
    so the client can extrapolate locally. Spec: v2 section of
    COCKPIT_MINI_V1_SPEC.md."""

    def test_no_match_count_mirrors_state(self):
        s = _fresh_state()
        _seed_segments(s)
        s.no_match_count = 7
        payload = server.compute_cockpit_mini_payload(s, now=100.0)
        assert payload["no_match_count"] == 7

    def test_tier2_gate_matches_cfg(self):
        s = _fresh_state()
        _seed_segments(s)
        payload = server.compute_cockpit_mini_payload(s, now=100.0)
        expected = int(server.CFG.get("tier2_min_no_match_streak", 3))
        assert payload["tier2_gate"] == expected

    def test_tier3_gate_matches_emergency_threshold_constant(self):
        s = _fresh_state()
        _seed_segments(s)
        payload = server.compute_cockpit_mini_payload(s, now=100.0)
        assert payload["tier3_gate"] == int(server.EMERGENCY_THRESHOLD)

    def test_tick_estimate_s_falls_back_to_floor_with_no_history(self):
        s = _fresh_state()
        _seed_segments(s)
        floor = float(server.CFG.get("sliding_hop_s", 0.6))
        payload = server.compute_cockpit_mini_payload(s, now=100.0)
        assert payload["tick_estimate_s"] == pytest.approx(floor)

    def test_tick_estimate_s_uses_history_when_present(self):
        s = _fresh_state()
        _seed_segments(s)
        # Seed a 2.0s/tick history; well above the floor.
        s._no_match_tick_history = [10.0, 12.0, 14.0, 16.0, 18.0]
        payload = server.compute_cockpit_mini_payload(s, now=20.0)
        assert payload["tick_estimate_s"] == pytest.approx(2.0)

    def test_v2_fields_are_json_serializable(self):
        s = _fresh_state()
        _seed_segments(s)
        s.no_match_count = 5
        s._no_match_tick_history = [10.0, 12.0, 14.0]
        payload = server.compute_cockpit_mini_payload(s, now=15.0)
        # Each v2 field must round-trip through json without exotic types.
        for key in ("no_match_count", "tier2_gate", "tier3_gate",
                    "tick_estimate_s"):
            json.dumps({key: payload[key]})  # raises if not serialisable

    def test_payload_purity_v2_does_not_touch_history(self):
        # v2 helper is pure: calling the payload helper should NOT
        # append to _no_match_tick_history (only the cascade-increment
        # sites do that).
        s = _fresh_state()
        _seed_segments(s)
        s._no_match_tick_history = [10.0, 12.0, 14.0]
        before = list(s._no_match_tick_history)
        server.compute_cockpit_mini_payload(s, now=20.0)
        assert s._no_match_tick_history == before
