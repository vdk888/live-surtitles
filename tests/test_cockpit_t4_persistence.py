"""Cockpit T4 — per-session JSON persistence.

What T4 adds:
- Each server boot allocates a `session_id` = "YYYY-MM-DD_HH-MM-SS_<8hex>".
- Periodic snapshot every N seconds writes the entire telemetry buffer
  + config snapshot + session metadata to
  `{BASE_DIR}/sessions/{session_id}.json`.
- Atomic write: dump to .tmp, rename. Rename-after-write is atomic on
  most FSes; partial files never visible to the loader.
- A `serialize_session(state, session_id, started_at, version, config)`
  helper builds the JSON-ready dict from the live state.
- A `load_session(path)` helper does the reverse for replay (used by
  /api/sessions/<id>).

What MUST NOT change:
- T1 producer helpers untouched (they only append; persistence reads)
- find_match / matcher pipeline untouched
- AppState fields unchanged (we don't add session_id to AppState; it's
  scoped to main() local var since it's only relevant during runtime)
"""
import json
import sys
import time
from collections import deque
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import server  # noqa: E402


def _fresh_state():
    return server.AppState()


# ─── 1. session_id generation ────────────────────────────────────────────

class TestSessionId:

    def test_generate_session_id_format(self):
        sid = server.generate_session_id()
        # Pattern: YYYY-MM-DD_HH-MM-SS_<8hex>
        parts = sid.split("_")
        assert len(parts) == 3
        date, time_part, suffix = parts
        # date: YYYY-MM-DD
        assert len(date) == 10 and date[4] == "-" and date[7] == "-"
        # time: HH-MM-SS
        assert len(time_part) == 8 and time_part[2] == "-" and time_part[5] == "-"
        # suffix: 8 hex chars
        assert len(suffix) == 8
        assert all(c in "0123456789abcdef" for c in suffix)

    def test_two_calls_yield_different_ids(self):
        a = server.generate_session_id()
        b = server.generate_session_id()
        # The hex suffix must differ even within the same second
        assert a != b


# ─── 2. serialize_session — build the JSON-ready dict ────────────────────

class TestSerializeSession:

    def test_includes_metadata(self):
        s = _fresh_state()
        out = server.serialize_session(
            s,
            session_id="2026-05-05_19-36-28_abc12345",
            started_at_iso="2026-05-05T19:36:28+02:00",
            version="5.7",
            config={"match_threshold": 0.5},
        )
        assert out["session_id"] == "2026-05-05_19-36-28_abc12345"
        assert out["started_at"] == "2026-05-05T19:36:28+02:00"
        assert out["version"] == "5.7"
        assert out["config"] == {"match_threshold": 0.5}

    def test_includes_telemetry_buffers(self):
        s = _fresh_state()
        # Append a few events to each buffer
        server.record_match_event(s, ts=100.0, mode="B", seg_idx=5,
                                   confidence=0.8, skip_count=0,
                                   transcribe_time_ms=120, fr_text="hi")
        server.record_no_match_event(s, ts=110.0, streak=3,
                                       fr_text="garbage",
                                       transcribe_time_ms=80)
        server.record_periodic_sample(s, ts=120.0, expected_seg=10,
                                        expected_source="live",
                                        expected_conf=0.85)
        out = server.serialize_session(
            s,
            session_id="x",
            started_at_iso="x",
            version="5.7",
            config={},
        )
        assert "telemetry" in out
        # All buffer keys present, deques converted to lists for JSON
        for key in ("match_events", "no_match_events",
                    "cascade_series", "position_series",
                    "rescue_events", "settings_changes"):
            assert key in out["telemetry"]
            assert isinstance(out["telemetry"][key], list)
        assert len(out["telemetry"]["match_events"]) == 1
        assert len(out["telemetry"]["no_match_events"]) == 1
        assert len(out["telemetry"]["cascade_series"]) == 1
        assert len(out["telemetry"]["position_series"]) == 1

    def test_output_is_json_serializable(self):
        s = _fresh_state()
        # Add events with various data types to ensure clean JSON
        server.record_match_event(s, ts=100.0, mode="B", seg_idx=5,
                                   confidence=0.8, skip_count=0,
                                   transcribe_time_ms=120, fr_text="hi")
        server.record_rescue_event(s, ts=200.0, fired=True, cascade=25,
                                    from_pos=10, to_pos=87,
                                    expected_seg=85, similarity=0.62,
                                    pace_source="empirical", pace_conf=0.5)
        out = server.serialize_session(s, session_id="x",
                                         started_at_iso="x", version="5.7",
                                         config={})
        # Round-trip through JSON without errors
        s_json = json.dumps(out)
        loaded = json.loads(s_json)
        assert loaded["telemetry"]["match_events"][0]["mode"] == "B"
        assert loaded["telemetry"]["rescue_events"][0]["pace_source"] == "empirical"


# ─── 3. write_session_snapshot — atomic write ────────────────────────────

class TestWriteSessionSnapshot:

    def test_writes_json_file(self, tmp_path):
        s = _fresh_state()
        server.record_match_event(s, ts=100.0, mode="B", seg_idx=5,
                                   confidence=0.8, skip_count=0,
                                   transcribe_time_ms=120, fr_text="hi")
        path = tmp_path / "test_session.json"
        server.write_session_snapshot(
            s, path,
            session_id="2026-05-05_x",
            started_at_iso="iso",
            version="5.7",
            config={"k": 1},
        )
        assert path.exists()
        # Content is valid JSON
        with open(path) as f:
            data = json.load(f)
        assert data["session_id"] == "2026-05-05_x"
        assert len(data["telemetry"]["match_events"]) == 1

    def test_writes_atomically_via_tmp_rename(self, tmp_path):
        # The .tmp file should not exist after a successful write
        s = _fresh_state()
        path = tmp_path / "atomic_test.json"
        server.write_session_snapshot(
            s, path,
            session_id="x", started_at_iso="x",
            version="5.7", config={},
        )
        assert path.exists()
        # No leftover .tmp file
        tmp_files = list(tmp_path.glob("*.tmp"))
        assert tmp_files == []

    def test_creates_parent_dir_if_missing(self, tmp_path):
        # Path with non-existent intermediate dir
        s = _fresh_state()
        nested = tmp_path / "deep" / "sessions" / "out.json"
        server.write_session_snapshot(
            s, nested,
            session_id="x", started_at_iso="x",
            version="5.7", config={},
        )
        assert nested.exists()


# ─── 4. load_session — replay-mode loader ────────────────────────────────

class TestLoadSession:

    def test_load_after_write(self, tmp_path):
        s = _fresh_state()
        server.record_match_event(s, ts=100.0, mode="B", seg_idx=5,
                                   confidence=0.8, skip_count=0,
                                   transcribe_time_ms=120, fr_text="hi")
        path = tmp_path / "session.json"
        server.write_session_snapshot(
            s, path, session_id="x", started_at_iso="iso",
            version="5.7", config={"a": 1},
        )
        loaded = server.load_session(path)
        assert loaded["session_id"] == "x"
        assert len(loaded["telemetry"]["match_events"]) == 1

    def test_returns_none_for_missing(self, tmp_path):
        result = server.load_session(tmp_path / "nope.json")
        assert result is None

    def test_returns_none_for_malformed(self, tmp_path):
        bad = tmp_path / "bad.json"
        bad.write_text("{not json")
        result = server.load_session(bad)
        assert result is None


# ─── 5. list_session_files ──────────────────────────────────────────────

class TestListSessionFiles:

    def test_lists_session_ids(self, tmp_path):
        # Create a few sessions/{id}.json files
        for sid in ("2026-05-04_18-30-00_a1b2c3d4",
                    "2026-05-05_19-36-28_e5f6a7b8",
                    "2026-05-03_17-00-00_c9d0e1f2"):
            (tmp_path / f"{sid}.json").write_text("{}")
        # Plus an unrelated file that should be ignored
        (tmp_path / "README.md").write_text("hi")
        ids = server.list_session_files(tmp_path)
        assert isinstance(ids, list)
        assert len(ids) == 3
        # Sorted DESCENDING (newest first) — UI defaults to most recent
        assert ids == [
            "2026-05-05_19-36-28_e5f6a7b8",
            "2026-05-04_18-30-00_a1b2c3d4",
            "2026-05-03_17-00-00_c9d0e1f2",
        ]

    def test_handles_missing_dir(self, tmp_path):
        ids = server.list_session_files(tmp_path / "nope")
        assert ids == []
