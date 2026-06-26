"""Cockpit Phase 1 — T1: telemetry deques + producer wiring.

What T1 adds:
- AppState gets a `_telemetry` dict-of-deques. Each deque is a bounded
  ring buffer (maxlen) so memory is capped regardless of show length.
- Producer helpers that the existing matcher/rescue code calls to emit
  events: record_match_event, record_no_match_event, record_rescue_event,
  record_settings_change.
- All helpers are pure-state (no I/O); persistence to disk and
  REST/WS exposure come in T4/T5.

The deques:
  match_events       — every Tier 1/2/3 success
  no_match_events    — every NO_MATCH log line
  cascade_series     — periodic sample of (ts, no_match_count); 1Hz
  position_series    — periodic sample of (ts, current_pos, expected_seg, source)
  rescue_events      — Tier 3 fires + failures
  settings_changes   — slider tweaks via handle_operator_command

What MUST NOT change:
- Steps 1-6 + R1 helpers untouched
- find_match / tier2_match / try_emergency_rescue untouched
- AudioRecorder untouched
- Producer helpers do NOT mutate matcher state — they only append to
  the telemetry buffers
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import server  # noqa: E402


def _fresh_state():
    return server.AppState()


# ─── 1. AppState has the telemetry buffer ────────────────────────────────

class TestAppStateTelemetry:

    def test_telemetry_field_exists(self):
        s = _fresh_state()
        assert hasattr(s, "_telemetry")
        assert isinstance(s._telemetry, dict)

    def test_telemetry_has_required_buffers(self):
        s = _fresh_state()
        for key in ("match_events", "no_match_events",
                    "cascade_series", "position_series",
                    "rescue_events", "settings_changes"):
            assert key in s._telemetry, f"Missing telemetry buffer: {key}"

    def test_buffers_are_bounded(self):
        s = _fresh_state()
        for key, buf in s._telemetry.items():
            # Must have a finite maxlen — otherwise memory leaks over a long show
            assert hasattr(buf, "maxlen"), f"{key} not a deque"
            assert buf.maxlen is not None, f"{key} has no maxlen"
            assert buf.maxlen > 0, f"{key} maxlen non-positive"


# ─── 2. record_match_event ───────────────────────────────────────────────

class TestRecordMatchEvent:

    def test_appends_to_buffer(self):
        s = _fresh_state()
        server.record_match_event(s, ts=100.0, mode="B", seg_idx=5,
                                   confidence=0.78, skip_count=0,
                                   transcribe_time_ms=120, fr_text="hello")
        assert len(s._telemetry["match_events"]) == 1
        ev = s._telemetry["match_events"][0]
        # Each event should be a dict with the fields we pass in
        assert ev["ts"] == 100.0
        assert ev["mode"] == "B"
        assert ev["seg_idx"] == 5
        assert ev["conf"] == pytest.approx(0.78)
        assert ev["skip"] == 0

    def test_supports_all_three_tiers(self):
        s = _fresh_state()
        server.record_match_event(s, ts=100.0, mode="B", seg_idx=5,
                                   confidence=0.8, skip_count=0,
                                   transcribe_time_ms=120, fr_text="t1")
        server.record_match_event(s, ts=110.0, mode="B2", seg_idx=10,
                                   confidence=0.7, skip_count=4,
                                   transcribe_time_ms=200, fr_text="t2")
        server.record_match_event(s, ts=130.0, mode="B3", seg_idx=87,
                                   confidence=0.6, skip_count=80,
                                   transcribe_time_ms=180, fr_text="t3")
        modes = [ev["mode"] for ev in s._telemetry["match_events"]]
        assert modes == ["B", "B2", "B3"]

    def test_respects_buffer_cap(self):
        s = _fresh_state()
        cap = s._telemetry["match_events"].maxlen
        for i in range(cap + 50):
            server.record_match_event(s, ts=float(i), mode="B", seg_idx=i,
                                       confidence=0.5, skip_count=0,
                                       transcribe_time_ms=100, fr_text=f"x{i}")
        assert len(s._telemetry["match_events"]) == cap
        # Tail kept (newest entries)
        assert s._telemetry["match_events"][-1]["seg_idx"] == cap + 49


# ─── 3. record_no_match_event ────────────────────────────────────────────

class TestRecordNoMatchEvent:

    def test_appends_no_match(self):
        s = _fresh_state()
        server.record_no_match_event(s, ts=100.0, streak=5,
                                       fr_text="some transcription",
                                       transcribe_time_ms=120)
        assert len(s._telemetry["no_match_events"]) == 1
        ev = s._telemetry["no_match_events"][0]
        assert ev["ts"] == 100.0
        assert ev["streak"] == 5
        assert "transcription" in ev["fr"]


# ─── 4. record_rescue_event ──────────────────────────────────────────────

class TestRecordRescueEvent:

    def test_appends_rescue_fired(self):
        s = _fresh_state()
        server.record_rescue_event(s, ts=200.0, fired=True,
                                    cascade=25, from_pos=10, to_pos=87,
                                    expected_seg=85, similarity=0.62,
                                    pace_source="empirical", pace_conf=0.5)
        assert len(s._telemetry["rescue_events"]) == 1
        ev = s._telemetry["rescue_events"][0]
        assert ev["ts"] == 200.0
        assert ev["fired"] is True
        assert ev["from_pos"] == 10
        assert ev["to_pos"] == 87
        assert ev["pace_source"] == "empirical"

    def test_appends_rescue_failed(self):
        s = _fresh_state()
        server.record_rescue_event(s, ts=200.0, fired=False,
                                    cascade=25, from_pos=10, to_pos=None,
                                    expected_seg=85, similarity=None,
                                    pace_source="live", pace_conf=0.6)
        ev = s._telemetry["rescue_events"][0]
        assert ev["fired"] is False
        assert ev["to_pos"] is None


# ─── 5. record_settings_change ───────────────────────────────────────────

class TestRecordSettingsChange:

    def test_appends_change(self):
        s = _fresh_state()
        server.record_settings_change(s, ts=100.0,
                                        key="match_threshold",
                                        old=0.50, new=0.55)
        assert len(s._telemetry["settings_changes"]) == 1
        ev = s._telemetry["settings_changes"][0]
        assert ev["ts"] == 100.0
        assert ev["key"] == "match_threshold"
        assert ev["old"] == 0.50
        assert ev["new"] == 0.55

    def test_skips_no_op_changes(self):
        # If old == new, don't bother recording — operator wiggle without
        # actually changing the value
        s = _fresh_state()
        server.record_settings_change(s, ts=100.0,
                                        key="match_threshold",
                                        old=0.50, new=0.50)
        assert len(s._telemetry["settings_changes"]) == 0


# ─── 6. record_periodic_sample (1Hz cascade + position snapshot) ─────────

class TestRecordPeriodicSample:

    def test_appends_cascade_and_position(self):
        s = _fresh_state()
        s.no_match_count = 7
        s.current_pos = 42
        server.record_periodic_sample(s, ts=100.0,
                                        expected_seg=45,
                                        expected_source="live",
                                        expected_conf=0.85)
        assert len(s._telemetry["cascade_series"]) == 1
        assert len(s._telemetry["position_series"]) == 1
        c = s._telemetry["cascade_series"][0]
        p = s._telemetry["position_series"][0]
        assert c["ts"] == 100.0
        assert c["streak"] == 7
        assert p["ts"] == 100.0
        assert p["pos"] == 42
        assert p["expected"] == 45
        assert p["source"] == "live"

    def test_handles_no_anchor(self):
        # Before show is anchored, expected_seg is None — that's fine
        s = _fresh_state()
        s.no_match_count = 0
        s.current_pos = 0
        server.record_periodic_sample(s, ts=50.0,
                                        expected_seg=None,
                                        expected_source=None,
                                        expected_conf=0.0)
        p = s._telemetry["position_series"][0]
        assert p["expected"] is None
        assert p["source"] is None
