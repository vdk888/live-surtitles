"""Cockpit T5 — REST endpoint integration tests.

Spins up an aiohttp test client (no real Whisper / Tier 2 / mic) and
exercises every cockpit REST endpoint:

  GET  /api/sessions
  GET  /api/sessions/current
  GET  /api/sessions/{id}
  GET  /api/thresholds
  GET  /api/pace-table
  POST /api/goto-expected
  POST /api/marks

Uses aiohttp.test_utils to drive the create_app() factory directly. No
real audio pipeline; the server's Whisper + ParallelPipeline are
heavyweight and not relevant to REST handlers.
"""
import json
import sys
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import AioHTTPTestCase

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import server  # noqa: E402


class _AppHarness(AioHTTPTestCase):
    """Minimal aiohttp test base that spins up just create_app()."""

    async def get_application(self):
        # Fresh state for each test instance so tests don't bleed
        server.state = server.AppState()
        # Allocate a session so /api/sessions/current returns 200
        server.state._cockpit_session_id = "2026-05-05_19-00-00_testtest"
        server.state._cockpit_session_started_iso = "2026-05-05T19:00:00"
        server.state._cockpit_session_path = None  # not used in API tests
        # A small loaded pace_table for /api/pace-table
        server.state._pace_table = {0: 0.0, 1: 5.5, 100: 459.5}
        # A few segments so /api/goto-expected has something to validate against
        server.state.segments = [
            server.Segment(id=str(i), fr=f"fr{i}", en=f"en{i}")
            for i in range(200)
        ]
        return server.create_app()


class TestApiSessions(_AppHarness):

    async def test_lists_current_and_available(self):
        resp = await self.client.get("/api/sessions")
        assert resp.status == 200
        body = await resp.json()
        assert "current" in body
        assert "available" in body
        assert body["current"] == "2026-05-05_19-00-00_testtest"
        assert isinstance(body["available"], list)


class TestApiSessionCurrent(_AppHarness):

    async def test_returns_live_telemetry(self):
        # Append one event so we know the live buffer is being read
        server.record_match_event(server.state, ts=100.0, mode="B",
                                    seg_idx=5, confidence=0.8, skip_count=0,
                                    transcribe_time_ms=120, fr_text="hi")
        resp = await self.client.get("/api/sessions/current")
        assert resp.status == 200
        body = await resp.json()
        assert body["session_id"] == "2026-05-05_19-00-00_testtest"
        assert body["version"] == server.__version__
        assert "telemetry" in body
        assert len(body["telemetry"]["match_events"]) == 1
        assert body["telemetry"]["match_events"][0]["mode"] == "B"

    async def test_503_when_session_not_initialized(self):
        # Wipe session id to simulate pre-init state
        server.state._cockpit_session_id = None
        resp = await self.client.get("/api/sessions/current")
        assert resp.status == 503


class TestApiSessionById(_AppHarness):

    async def test_404_for_missing(self):
        resp = await self.client.get("/api/sessions/nonexistent_id")
        assert resp.status == 404

    async def test_400_for_path_traversal(self):
        # Should reject anything with .. or / or \ in the id
        for bad in ("../etc/passwd", "..\\windows\\system32", "foo/bar"):
            # aiohttp will URL-encode but the raw comparison happens
            # in our handler. Use unencoded path so the route param
            # actually receives those chars (test-client tolerates).
            resp = await self.client.get(f"/api/sessions/{bad}")
            # Either 400 (our reject) or 404 (URL didn't even reach our handler)
            # — both are acceptable rejections; the key is no 200/sensitive read.
            assert resp.status in (400, 404)


class TestApiThresholds(_AppHarness):

    async def test_returns_all_keys(self):
        resp = await self.client.get("/api/thresholds")
        assert resp.status == 200
        body = await resp.json()
        for key in ("match_threshold", "tier2_threshold", "tier2_max_skip",
                    "tier2_min_no_match_streak", "match_window_forward",
                    "match_window_backward", "energy_threshold",
                    "EMERGENCY_THRESHOLD", "EMERGENCY_MIN_CONF",
                    "EMERGENCY_MATCH_THRESHOLD", "EMERGENCY_RANGE_HALFWIDTH"):
            assert key in body, f"Missing threshold: {key}"

    async def test_emergency_constants_match_module_constants(self):
        resp = await self.client.get("/api/thresholds")
        body = await resp.json()
        assert body["EMERGENCY_THRESHOLD"] == server.EMERGENCY_THRESHOLD
        assert body["EMERGENCY_MIN_CONF"] == server.EMERGENCY_MIN_CONF


class TestApiPaceTable(_AppHarness):

    async def test_returns_loaded_table(self):
        resp = await self.client.get("/api/pace-table")
        assert resp.status == 200
        body = await resp.json()
        assert body["n_segments"] == 3
        # Keys are str (JSON-compat); values float
        assert "0" in body["pace_table"]
        assert body["pace_table"]["0"] == 0.0
        assert body["pace_table"]["100"] == 459.5

    async def test_404_when_no_table_loaded(self):
        server.state._pace_table = None
        resp = await self.client.get("/api/pace-table")
        assert resp.status == 404


class TestApiGotoExpected(_AppHarness):

    async def test_400_for_non_int_target(self):
        resp = await self.client.post("/api/goto-expected",
                                        json={"target_seg": "abc"})
        assert resp.status == 400

    async def test_400_for_out_of_range(self):
        resp = await self.client.post("/api/goto-expected",
                                        json={"target_seg": 99999})
        assert resp.status == 400
        resp = await self.client.post("/api/goto-expected",
                                        json={"target_seg": -1})
        assert resp.status == 400

    async def test_503_when_no_segments_loaded(self):
        server.state.segments = []
        resp = await self.client.post("/api/goto-expected",
                                        json={"target_seg": 5})
        assert resp.status == 503


class TestApiMarks(_AppHarness):

    async def test_post_appends_mark_to_telemetry(self):
        resp = await self.client.post("/api/marks",
                                        json={"label": "scene 5 entrance",
                                              "ts": 1234.5})
        assert resp.status == 200
        body = await resp.json()
        assert body["ok"] is True
        assert body["mark"]["label"] == "scene 5 entrance"
        # Verify it landed in the telemetry buffer
        marks = list(server.state._telemetry["marks"])
        assert len(marks) == 1
        assert marks[0]["label"] == "scene 5 entrance"
        assert marks[0]["ts"] == 1234.5

    async def test_post_without_ts_uses_server_clock(self):
        resp = await self.client.post("/api/marks",
                                        json={"label": "test"})
        assert resp.status == 200
        body = await resp.json()
        assert "ts" in body["mark"]
        assert isinstance(body["mark"]["ts"], float)
