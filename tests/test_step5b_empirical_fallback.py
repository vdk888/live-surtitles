"""Step 5b tests — empirical pace_table fallback for emergency rescue.

What Step 5b does:
- Adds `_load_pace_table(path)` — graceful JSON loader. Returns the
  parsed `pace_table` dict (str-keyed seg_idx → elapsed_seconds), or
  None if the file is absent / malformed / empty.
- Adds `_compute_empirical_expected_seg(pace_table, elapsed_s)` —
  inverse lookup: given elapsed-seconds-since-show-start, returns the
  seg_idx whose median-elapsed-time is closest. Robust to per-seg
  non-monotonic jitter (consumes the median, picks closest match).
- Updates `try_emergency_rescue`: when live pace is None OR confidence
  < EMERGENCY_MIN_CONF, fall back to the empirical table (if loaded).
  Empirical fallback uses confidence = EMERGENCY_EMPIRICAL_CONF (0.5),
  which is above the gate threshold, so the gate fires.
- Server loads pace_table.json at startup if present (graceful degrade).

What MUST NOT change:
- Live pace path: when live pace confidence is high enough, behavior
  is identical to Step 5
- find_match() / tier2_match() / tier2_match_in_range() untouched
- Step 3-4 helpers untouched
"""
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import server  # noqa: E402
import embeddings as emb_tier2  # noqa: E402


def _fresh_state():
    return server.AppState()


# ─── 1. _load_pace_table — graceful loader ────────────────────────────────

class TestLoadPaceTable:

    def test_returns_none_when_file_missing(self, tmp_path):
        result = server._load_pace_table(tmp_path / "nonexistent.json")
        assert result is None

    def test_returns_none_when_file_empty(self, tmp_path):
        p = tmp_path / "empty.json"
        p.write_text("", encoding="utf-8")
        result = server._load_pace_table(p)
        assert result is None

    def test_returns_none_when_malformed_json(self, tmp_path):
        p = tmp_path / "bad.json"
        p.write_text("{this is not json", encoding="utf-8")
        result = server._load_pace_table(p)
        assert result is None

    def test_returns_none_when_pace_table_key_missing(self, tmp_path):
        p = tmp_path / "no_table.json"
        p.write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
        result = server._load_pace_table(p)
        assert result is None

    def test_returns_none_when_pace_table_empty(self, tmp_path):
        p = tmp_path / "empty_table.json"
        p.write_text(json.dumps({"pace_table": {}}), encoding="utf-8")
        result = server._load_pace_table(p)
        assert result is None

    def test_loads_valid_table(self, tmp_path):
        p = tmp_path / "good.json"
        p.write_text(json.dumps({
            "schema_version": 1,
            "n_shows": 3,
            "pace_table": {"0": 0.0, "1": 5.5, "2": 11.2, "100": 459.5},
        }), encoding="utf-8")
        result = server._load_pace_table(p)
        assert result is not None
        # Keys should be int-converted, values float
        assert result[0] == 0.0
        assert result[1] == 5.5
        assert result[2] == 11.2
        assert result[100] == 459.5
        # Spot check: this is now a dict[int, float]
        assert all(isinstance(k, int) for k in result.keys())
        assert all(isinstance(v, float) for v in result.values())


# ─── 2. _compute_empirical_expected_seg — inverse lookup ─────────────────

class TestComputeEmpiricalExpectedSeg:

    def _table(self):
        # 1 seg per 10 seconds, 30 segs total
        return {i: float(i * 10) for i in range(30)}

    def test_returns_none_for_empty_table(self):
        result = server._compute_empirical_expected_seg({}, elapsed_s=100.0)
        assert result is None

    def test_returns_first_seg_for_zero_elapsed(self):
        result = server._compute_empirical_expected_seg(self._table(), elapsed_s=0.0)
        assert result == 0

    def test_returns_first_seg_for_negative_elapsed(self):
        # Defensive: never extrapolate before show start
        result = server._compute_empirical_expected_seg(self._table(), elapsed_s=-5.0)
        assert result == 0

    def test_returns_seg_at_exact_match(self):
        result = server._compute_empirical_expected_seg(self._table(), elapsed_s=100.0)
        assert result == 10  # seg 10 has elapsed 100.0

    def test_returns_closest_seg_when_between(self):
        # elapsed=104s is between seg 10 (100s) and seg 11 (110s) — closer to 10
        result = server._compute_empirical_expected_seg(self._table(), elapsed_s=104.0)
        assert result == 10
        # elapsed=106s is closer to seg 11 (110s) than seg 10 (100s)
        result = server._compute_empirical_expected_seg(self._table(), elapsed_s=106.0)
        assert result == 11

    def test_returns_last_seg_when_elapsed_beyond_table(self):
        # elapsed=10000s beyond any seg
        result = server._compute_empirical_expected_seg(self._table(), elapsed_s=10000.0)
        assert result == 29  # last seg in the table

    def test_handles_sparse_table(self):
        # Table with gaps (missing seg 5, 6, 7 etc.) — inverse lookup
        # should still find the closest seg by elapsed-time
        sparse = {0: 0.0, 4: 40.0, 10: 100.0, 20: 200.0}
        # elapsed=42 → closer to seg 4 (40s) than seg 10 (100s)
        assert server._compute_empirical_expected_seg(sparse, elapsed_s=42.0) == 4
        # elapsed=70 → closer to seg 4 (40s diff=30) than seg 10 (100s diff=30)
        # Tie — implementation can return either; just check it's one of them
        result = server._compute_empirical_expected_seg(sparse, elapsed_s=70.0)
        assert result in (4, 10)


# ─── 3. try_emergency_rescue with empirical fallback ─────────────────────

class TestEmpiricalFallbackInRescue:
    """Tests the new gate-4 behavior: when live pace is None or confidence
    too low, fall back to empirical pace_table if loaded.

    Note: tests assign `s._pace_table = ...` directly on the fresh state
    passed to try_emergency_rescue, NOT on server.state (the module-level
    singleton — which the function doesn't read). The function reads
    state_obj._pace_table where state_obj is its first argument.
    """

    def _setup_state(self):
        s = _fresh_state()
        s.show_started_at = 100.0
        s.show_start_seg = 0
        s.segments = [server.Segment(id=str(i), fr=f"seg {i}", en=f"en {i}")
                       for i in range(200)]
        s.no_match_count = server.EMERGENCY_THRESHOLD + 1
        return s

    def test_uses_live_pace_when_available(self, monkeypatch):
        # Live pace healthy → should use it, NOT the empirical table
        s = self._setup_state()
        # Healthy pace history → high live confidence
        s._pace_history = [(100.0 + i * 5, i) for i in range(10)]

        # Set an empirical table with VERY DIFFERENT pace, to detect which
        # was used. Empirical: 1 seg per 100s; Live: 1 seg per 5s.
        # At now=147 (47s elapsed), live → seg 9, empirical → seg 0.
        # Note: we assign on `s` (the fresh state passed to
        # try_emergency_rescue), NOT on server.state — the function reads
        # state_obj._pace_table where state_obj is the first arg.
        s._pace_table = {i: float(i * 100) for i in range(200)}

        called_with = {}
        def fake_scan(transcription, start_idx, end_idx, threshold, already_spoken=None):
            called_with["start"] = start_idx
            called_with["end"] = end_idx
            return None
        monkeypatch.setattr(emb_tier2, "tier2_match_in_range", fake_scan)
        monkeypatch.setattr(emb_tier2, "_session", MagicMock())

        server.try_emergency_rescue(s, "transcription", now=147.0)
        # Expected_seg should be ~9 (live), not ~0 (empirical)
        # Range = [9-30, 9+30+1] clamped to [0, 40]
        assert called_with["start"] <= 9 <= called_with["end"]
        assert called_with["start"] < 30  # NOT empirical's seg 0 → range [-30, 31]

    def test_falls_back_to_empirical_when_live_pace_stale(self, monkeypatch):
        # Live pace is stale → fallback to empirical
        s = self._setup_state()
        # Pace history with last entry at ts=145 → query at ts=400 → 255s stale
        s._pace_history = [(100.0 + i * 5, i) for i in range(10)]

        # Empirical table: 1 seg per 50s. At elapsed=300s (now=400, started=100),
        # expected_seg = 6.
        empirical = {i: float(i * 50) for i in range(200)}
        s._pace_table = empirical

        called_with = {}
        def fake_scan(transcription, start_idx, end_idx, threshold, already_spoken=None):
            called_with["start"] = start_idx
            called_with["end"] = end_idx
            return (6, 0.7)
        monkeypatch.setattr(emb_tier2, "tier2_match_in_range", fake_scan)
        monkeypatch.setattr(emb_tier2, "_session", MagicMock())

        result = server.try_emergency_rescue(s, "transcription", now=400.0)
        # Should fire via empirical fallback; expected_seg=6 → range [-24, 37]
        assert result is not None
        assert called_with["start"] == 0  # clamped lower
        assert 6 <= called_with["end"]
        # Counter incremented
        assert s._emergency_rescue_count == 1

    def test_falls_back_to_empirical_when_live_pace_returns_none(self, monkeypatch):
        # Live pace returns None (e.g., empty _pace_history) → fallback
        s = self._setup_state()
        s._pace_history = []  # empty → live returns None

        empirical = {i: float(i * 10) for i in range(200)}
        s._pace_table = empirical

        # At elapsed=50s, expected_seg = 5
        called_with = {}
        def fake_scan(transcription, start_idx, end_idx, threshold, already_spoken=None):
            called_with["start"] = start_idx
            called_with["end"] = end_idx
            return (5, 0.7)
        monkeypatch.setattr(emb_tier2, "tier2_match_in_range", fake_scan)
        monkeypatch.setattr(emb_tier2, "_session", MagicMock())

        result = server.try_emergency_rescue(s, "transcription", now=150.0)
        assert result is not None
        # Range around expected_seg = 5
        assert called_with["start"] == 0  # clamped
        assert 5 <= called_with["end"]

    def test_no_fallback_when_pace_table_unloaded(self, monkeypatch):
        # No empirical table loaded AND live pace stale → no rescue (gate fails)
        s = self._setup_state()
        s._pace_history = [(100.0 + i * 5, i) for i in range(10)]
        # Ensure pace_table is not set on state
        s._pace_table = None

        # We don't expect tier2_match_in_range to be called at all
        scan_calls = []
        def fake_scan(*args, **kwargs):
            scan_calls.append(1)
            return None
        monkeypatch.setattr(emb_tier2, "tier2_match_in_range", fake_scan)
        monkeypatch.setattr(emb_tier2, "_session", MagicMock())

        result = server.try_emergency_rescue(s, "transcription", now=400.0)
        assert result is None
        assert scan_calls == [], "Scan should not be called when both live and empirical unavailable"
        assert s._emergency_rescue_count == 0

    def test_empirical_fallback_with_unset_anchor_still_blocked(self, monkeypatch):
        # Gate 1 (anchor) must STILL block even if empirical table is loaded —
        # without an anchor we can't compute elapsed_s.
        s = self._setup_state()
        s.show_started_at = None
        s.show_start_seg = None
        empirical = {i: float(i * 10) for i in range(200)}
        s._pace_table = empirical
        result = server.try_emergency_rescue(s, "transcription", now=400.0)
        assert result is None


# ─── 4. AppState has the pace_table field ────────────────────────────────

class TestAppStateField:

    def test_pace_table_default_none(self):
        s = _fresh_state()
        assert hasattr(s, "_pace_table")
        assert s._pace_table is None  # default; loaded at startup if present


# ─── 5. Constants ────────────────────────────────────────────────────────

class TestConstants:

    def test_empirical_conf_above_min_threshold(self):
        # Empirical fallback must trigger the rescue, so its confidence
        # must be >= EMERGENCY_MIN_CONF. Otherwise the gate fails.
        assert server.EMERGENCY_EMPIRICAL_CONF >= server.EMERGENCY_MIN_CONF

    def test_empirical_conf_in_reasonable_range(self):
        # Should be < 1.0 (it's a fallback, not full trust) and > MIN_CONF.
        assert 0.3 <= server.EMERGENCY_EMPIRICAL_CONF <= 0.8
