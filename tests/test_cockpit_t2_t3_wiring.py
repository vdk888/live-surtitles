"""Cockpit T2 + T3 — source-level wiring tests.

What this verifies (via grep on server.py source — same pattern as
test_step3_show_start.py / test_step5_emergency_rescue.py):

T2 wiring:
- Both Tier 1 success branches call record_match_event(state, ts=, mode="B", ...)
- Tier 2 success branch calls record_match_event(state, ts=, mode="B2", ...)
- Tier 3 success branch calls record_match_event(state, ts=, mode="B3", ...)
- Tier 3 success branch ALSO calls record_rescue_event(state, ts=, fired=True, ...)
- Tier 3 failure path calls record_rescue_event(state_obj, ts=, fired=False, ...)
- NO_MATCH path calls record_no_match_event(state, ts=, ...)
- Main loop 1Hz tick calls record_periodic_sample(state, ts=, ...)

T3 wiring:
- handle_operator_command captures _old_for_telem BEFORE branches mutate CFG
- handle_operator_command calls record_settings_change(state, ts=, key=, old=, new=) at the end

T5 (REST/WS) wiring:
- Producers schedule _broadcast_telem_event for live streaming
- record_periodic_sample broadcasts a "telemetry_periodic" message

These tests are pure source-grep; no need to actually run the pipeline.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture
def server_src():
    return (ROOT / "server.py").read_text(encoding="utf-8")


# ─── T2 — match/no_match/rescue producers wired in ───────────────────────


class TestT2MatchEventWiring:

    def test_two_tier1_success_paths_record(self, server_src):
        # Both Tier 1 success paths should call record_match_event with mode="B"
        count = server_src.count('record_match_event(state, ts=now, mode="B"')
        assert count == 2, (
            f"Expected exactly 2 calls to record_match_event(mode=B) in Tier 1 "
            f"success paths (FAST_ADVANCE + normal); found {count}."
        )

    def test_tier2_path_records_b2(self, server_src):
        # Tier 2 success path. The ts arg may be a literal time.monotonic()
        # or a captured variable (e.g., _now2) so we just check the mode.
        assert 'record_match_event(state, ts=_now2, mode="B2"' in server_src \
            or 'record_match_event(state, ts=time.monotonic(), mode="B2"' in server_src, (
            "Tier 2 success path must call record_match_event with mode='B2'"
        )

    def test_tier3_path_records_b3(self, server_src):
        # Tier 3 success path
        assert 'record_match_event(state, ts=_now3, mode="B3"' in server_src \
            or 'record_match_event(state, ts=time.monotonic(), mode="B3"' in server_src, (
            "Tier 3 success path must call record_match_event with mode='B3'"
        )


class TestT2NoMatchWiring:

    def test_no_match_path_records(self, server_src):
        assert "record_no_match_event(state, ts=time.monotonic()," in server_src, (
            "NO_MATCH path must call record_no_match_event"
        )


class TestT2RescueWiring:

    def test_rescue_fired_path_records(self, server_src):
        # In try_emergency_rescue success branch
        assert "record_rescue_event(state_obj, ts=now, fired=True" in server_src, (
            "try_emergency_rescue success path must call record_rescue_event(fired=True)"
        )

    def test_rescue_failed_path_records(self, server_src):
        # In try_emergency_rescue failure branch
        assert "record_rescue_event(state_obj, ts=now, fired=False" in server_src, (
            "try_emergency_rescue failure path must call record_rescue_event(fired=False)"
        )


class TestT2PeriodicSampleWiring:

    def test_main_loop_calls_periodic_sample(self, server_src):
        # In the main loop 1Hz tick
        assert "record_periodic_sample(state, ts=now_mono" in server_src, (
            "Main loop 1Hz tick must call record_periodic_sample"
        )


# ─── T3 — settings-change tracking ──────────────────────────────────────

class TestT3SettingsWiring:

    def test_handler_captures_old_value(self, server_src):
        # The handler must snapshot the old value BEFORE the branches mutate CFG
        assert "_old_for_telem = CFG.get(key, None)" in server_src, (
            "handle_operator_command must capture _old_for_telem BEFORE "
            "any branch mutates CFG"
        )

    def test_handler_records_change(self, server_src):
        assert "record_settings_change(state, ts=time.monotonic()" in server_src, (
            "handle_operator_command must call record_settings_change at the "
            "end of the setting branch"
        )

    def test_old_capture_is_before_mutations(self, server_src):
        # The capture must happen before the first `key == "vad_threshold"` branch
        capture_pos = server_src.find("_old_for_telem = CFG.get(key, None)")
        first_branch_pos = server_src.find('if key == "vad_threshold":')
        assert capture_pos > 0 and first_branch_pos > 0
        assert capture_pos < first_branch_pos, (
            "_old_for_telem must be captured BEFORE any mutation branch — "
            "otherwise we'd record the new value as both old and new."
        )

    def test_record_call_is_after_mutations(self, server_src):
        # The record call must happen AFTER save_config (which is the last
        # step in the setting branch)
        record_pos = server_src.find("record_settings_change(state, ts=time.monotonic()")
        save_pos = server_src.rfind("save_config()")
        assert record_pos > 0 and save_pos > 0
        assert record_pos > save_pos, (
            "record_settings_change must be called AFTER save_config — the "
            "value at change-time should be the persisted value."
        )


# ─── T5 — WS broadcast wiring ────────────────────────────────────────────

class TestT5BroadcastWiring:

    def test_broadcast_helper_exists(self, server_src):
        assert "def _broadcast_telem_event(category" in server_src

    def test_match_event_producer_broadcasts(self, server_src):
        # record_match_event should call _broadcast_telem_event
        # Find the function body
        start = server_src.find("def record_match_event(state_obj")
        end = server_src.find("\n\ndef ", start + 1)
        body = server_src[start:end]
        assert "_broadcast_telem_event" in body, (
            "record_match_event must broadcast via _broadcast_telem_event"
        )

    def test_no_match_event_producer_broadcasts(self, server_src):
        start = server_src.find("def record_no_match_event(state_obj")
        end = server_src.find("\n\ndef ", start + 1)
        body = server_src[start:end]
        assert "_broadcast_telem_event" in body

    def test_rescue_event_producer_broadcasts(self, server_src):
        start = server_src.find("def record_rescue_event(state_obj")
        end = server_src.find("\n\ndef ", start + 1)
        body = server_src[start:end]
        assert "_broadcast_telem_event" in body

    def test_settings_change_producer_broadcasts(self, server_src):
        start = server_src.find("def record_settings_change(state_obj")
        end = server_src.find("\n\ndef ", start + 1)
        body = server_src[start:end]
        assert "_broadcast_telem_event" in body

    def test_periodic_sample_broadcasts_periodic_message(self, server_src):
        start = server_src.find("def record_periodic_sample(state_obj")
        end = server_src.find("\n\ndef ", start + 1)
        body = server_src[start:end]
        # Periodic sample uses its own bundled message type, not _broadcast_telem_event
        assert '"type": "telemetry_periodic"' in body


# ─── End-to-end smoke: record → serialize → load → verify ────────────────


class TestEndToEndPersistence:
    """Full path: record events, serialize to JSON, load back, verify
    nothing is lost. This catches schema mismatches between producers
    and serializers."""

    def test_round_trip_preserves_all_event_types(self, tmp_path):
        import server
        s = server.AppState()
        # Record one of each event type
        server.record_match_event(s, ts=100.0, mode="B", seg_idx=5,
                                    confidence=0.78, skip_count=0,
                                    transcribe_time_ms=120, fr_text="t1 fr")
        server.record_match_event(s, ts=110.0, mode="B2", seg_idx=10,
                                    confidence=0.72, skip_count=4,
                                    transcribe_time_ms=200, fr_text="t2 fr")
        server.record_match_event(s, ts=130.0, mode="B3", seg_idx=85,
                                    confidence=0.6, skip_count=70,
                                    transcribe_time_ms=180, fr_text="t3 fr")
        server.record_no_match_event(s, ts=140.0, streak=5,
                                       fr_text="garbage transcription",
                                       transcribe_time_ms=80)
        server.record_rescue_event(s, ts=150.0, fired=True, cascade=25,
                                     from_pos=10, to_pos=87,
                                     expected_seg=85, similarity=0.62,
                                     pace_source="empirical", pace_conf=0.5)
        server.record_rescue_event(s, ts=160.0, fired=False, cascade=25,
                                     from_pos=87, to_pos=None,
                                     expected_seg=120, similarity=None,
                                     pace_source="live", pace_conf=0.6)
        server.record_settings_change(s, ts=170.0, key="match_threshold",
                                        old=0.50, new=0.55)
        server.record_periodic_sample(s, ts=180.0, expected_seg=90,
                                        expected_source="live",
                                        expected_conf=0.85)

        # Serialize + write
        path = tmp_path / "session.json"
        ok = server.write_session_snapshot(
            s, path, session_id="2026-05-05_x",
            started_at_iso="2026-05-05T19:00:00",
            version="5.7", config={"match_threshold": 0.55},
        )
        assert ok is True

        # Load + verify
        loaded = server.load_session(path)
        assert loaded is not None
        assert loaded["session_id"] == "2026-05-05_x"
        assert loaded["version"] == "5.7"

        telem = loaded["telemetry"]
        assert len(telem["match_events"]) == 3
        assert {ev["mode"] for ev in telem["match_events"]} == {"B", "B2", "B3"}
        assert len(telem["no_match_events"]) == 1
        assert len(telem["rescue_events"]) == 2
        # One fired, one failed
        fired_states = {ev["fired"] for ev in telem["rescue_events"]}
        assert fired_states == {True, False}
        assert len(telem["settings_changes"]) == 1
        assert telem["settings_changes"][0]["key"] == "match_threshold"
        assert len(telem["cascade_series"]) == 1
        assert len(telem["position_series"]) == 1
        assert len(telem["audio_series"]) == 1  # added in Phase 2 prep
