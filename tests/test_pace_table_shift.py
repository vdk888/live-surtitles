"""pace_table.json auto-reindex on structural script edits (2026-05-11).

When the operator splits or merges segments, pace_table.json's
positional keys go stale. The handlers automatically shift the table
in-memory + on disk so the matcher uses the correct mapping
immediately (no restart needed for pace_table specifically — the
restart is for state.segments / embeddings cache only).

These tests cover the pure `_shift_pace_table` math and the disk
round-trip via `_reindex_pace_table_on_disk`.

Schema being shifted (per pace_table.json):
  - pace_table:           dict[str_seg_idx -> float_seconds]
  - alignment_confidence: dict[str_seg_idx -> float_score]
  - skipped_seg_idx:      list[int]
  - n_segments:           scalar
"""
import json
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import server  # noqa: E402


# ── Fixture: a minimal pace_table payload ─────────────────────────


def _sample_pace_table(n=5):
    """Build a small pace_table.json-shaped dict with N segments.

    pace_table:           {"0": 0.0, "1": 10.0, ..., "N-1": 40.0}
    alignment_confidence: {"0": 1.0, "1": 0.5, ...}
    skipped_seg_idx:      [2, 4]  (just to test list shifting)
    """
    return {
        "schema_version": 2,
        "method": "wav-aligned-interpolated",
        "source_wav": "test.wav",
        "n_segments": n,
        "n_aligned": n - 2,
        "n_skipped": 2,
        "n_interpolated": 0,
        "skipped_seg_idx": [2, 4],
        "show_runtime_seconds_p50": float(n * 10),
        "pace_table": {str(i): float(i * 10) for i in range(n)},
        "alignment_confidence": {str(i): (1.0 - i * 0.1) for i in range(n)},
    }


# ── Pure math: _shift_pace_table ─────────────────────────────────


class TestShiftSplit:
    """SPLIT at seg_idx N: keys > N shift up by 1; new key N+1 gets N's time."""

    def test_split_middle(self):
        data = _sample_pace_table(5)
        out = server._shift_pace_table(data, "split", seg_idx=2)
        # Before: keys 0,1,2,3,4 with times 0,10,20,30,40
        # After:  keys 0,1,2,3,4,5 with times 0,10,20,20,30,40
        #         (key 2 unchanged, new key 3 = old key 2's time,
        #          old keys 3,4 shift to 4,5)
        assert out["pace_table"]["0"] == 0.0
        assert out["pace_table"]["1"] == 10.0
        assert out["pace_table"]["2"] == 20.0
        assert out["pace_table"]["3"] == 20.0  # NEW row, inherits seg 2's time
        assert out["pace_table"]["4"] == 30.0  # was "3"
        assert out["pace_table"]["5"] == 40.0  # was "4"
        assert "6" not in out["pace_table"]
        assert out["n_segments"] == 6

    def test_split_at_zero(self):
        data = _sample_pace_table(3)
        out = server._shift_pace_table(data, "split", seg_idx=0)
        # Before: 0,1,2  → After: 0,1,2,3 with new row at idx 1
        assert out["pace_table"]["0"] == 0.0  # unchanged
        assert out["pace_table"]["1"] == 0.0  # NEW, inherits seg 0
        assert out["pace_table"]["2"] == 10.0  # was "1"
        assert out["pace_table"]["3"] == 20.0  # was "2"
        assert out["n_segments"] == 4

    def test_split_at_last(self):
        data = _sample_pace_table(3)
        out = server._shift_pace_table(data, "split", seg_idx=2)
        # Before: 0,1,2  → After: 0,1,2,3 with new row at idx 3
        assert out["pace_table"]["0"] == 0.0
        assert out["pace_table"]["1"] == 10.0
        assert out["pace_table"]["2"] == 20.0
        assert out["pace_table"]["3"] == 20.0  # NEW, inherits seg 2
        assert out["n_segments"] == 4

    def test_split_shifts_alignment_confidence(self):
        data = _sample_pace_table(4)
        out = server._shift_pace_table(data, "split", seg_idx=1)
        # confidences before: 0:1.0, 1:0.9, 2:0.8, 3:0.7
        # after split at 1:   0:1.0, 1:0.9, 2:0.0 (NEW), 3:0.8, 4:0.7
        assert out["alignment_confidence"]["0"] == pytest.approx(1.0)
        assert out["alignment_confidence"]["1"] == pytest.approx(0.9)
        assert out["alignment_confidence"]["2"] == pytest.approx(0.0)  # NEW
        assert out["alignment_confidence"]["3"] == pytest.approx(0.8)
        assert out["alignment_confidence"]["4"] == pytest.approx(0.7)

    def test_split_shifts_skipped_list(self):
        # Original skipped_seg_idx = [2, 4]
        # Split at 1 → keys > 1 shift up by 1: [3, 5] + new 2 = [2, 3, 5]
        data = _sample_pace_table(5)
        out = server._shift_pace_table(data, "split", seg_idx=1)
        assert sorted(out["skipped_seg_idx"]) == [2, 3, 5]

    def test_split_at_n_minus_one_skipped_handling(self):
        # If we split at the LAST seg, the new seg's idx > all existing
        # skipped entries. Skipped list gets the new idx appended, sorted.
        data = _sample_pace_table(5)  # skipped=[2,4]
        out = server._shift_pace_table(data, "split", seg_idx=4)
        # new seg at idx 5; existing keys 0-4 unchanged
        # skipped [2, 4] stays + new 5 = [2, 4, 5]
        assert sorted(out["skipped_seg_idx"]) == [2, 4, 5]

    def test_split_does_not_mutate_input(self):
        data = _sample_pace_table(3)
        snapshot = json.loads(json.dumps(data))  # deep copy
        server._shift_pace_table(data, "split", seg_idx=1)
        assert data == snapshot  # input unchanged


class TestShiftMerge:
    """MERGE at seg_idx N (absorbs N+1): keys > N+1 shift down; N+1 dropped."""

    def test_merge_middle(self):
        data = _sample_pace_table(5)
        out = server._shift_pace_table(data, "merge", seg_idx=2)
        # Before: 0,1,2,3,4 with times 0,10,20,30,40
        # After:  0,1,2,3   with times 0,10,20,40
        #         (key 2 stays at 20.0, old key 3 dropped, old key 4 → 3)
        assert out["pace_table"]["0"] == 0.0
        assert out["pace_table"]["1"] == 10.0
        assert out["pace_table"]["2"] == 20.0  # kept
        assert out["pace_table"]["3"] == 40.0  # was "4"
        assert "4" not in out["pace_table"]
        assert out["n_segments"] == 4

    def test_merge_at_zero(self):
        data = _sample_pace_table(4)
        out = server._shift_pace_table(data, "merge", seg_idx=0)
        # Before: 0,1,2,3  → After: 0,1,2 (merged 0+1, then 2,3 → 1,2)
        assert out["pace_table"]["0"] == 0.0  # kept
        assert "1" in out["pace_table"]
        assert out["pace_table"]["1"] == 20.0  # was "2"
        assert out["pace_table"]["2"] == 30.0  # was "3"
        assert "3" not in out["pace_table"]
        assert out["n_segments"] == 3

    def test_merge_keeps_better_confidence(self):
        # Confidence for the surviving seg = max of the two.
        data = _sample_pace_table(4)
        # confidences: 0:1.0, 1:0.9, 2:0.8, 3:0.7
        out = server._shift_pace_table(data, "merge", seg_idx=2)
        # seg 2 absorbs seg 3. Conf for new seg 2 = max(0.8, 0.7) = 0.8
        assert out["alignment_confidence"]["2"] == pytest.approx(0.8)
        # Now flip: when seg N+1 has better confidence, surviving seg
        # inherits it.
        data["alignment_confidence"]["2"] = 0.3
        data["alignment_confidence"]["3"] = 0.95
        out = server._shift_pace_table(data, "merge", seg_idx=2)
        assert out["alignment_confidence"]["2"] == pytest.approx(0.95)

    def test_merge_shifts_skipped_list(self):
        # Original skipped_seg_idx = [2, 4] in a 5-seg table
        # Merge at 1+2 → seg 2 dropped, seg 4 → 3
        # New skipped = [3]  (2 was dropped, 4 shifts to 3, the list
        # entry "2" is gone)
        data = _sample_pace_table(5)
        out = server._shift_pace_table(data, "merge", seg_idx=1)
        assert sorted(out["skipped_seg_idx"]) == [3]

    def test_merge_drops_skipped_at_seg_plus_one(self):
        # If seg_idx+1 was on the skipped list, it's removed entirely.
        data = _sample_pace_table(5)
        # skipped=[2,4]. Merge at seg_idx=3 → seg 4 dropped, seg 4 was
        # in skipped → removed; nothing else shifts (no entries > 4).
        out = server._shift_pace_table(data, "merge", seg_idx=3)
        assert sorted(out["skipped_seg_idx"]) == [2]

    def test_merge_does_not_mutate_input(self):
        data = _sample_pace_table(4)
        snapshot = json.loads(json.dumps(data))
        server._shift_pace_table(data, "merge", seg_idx=1)
        assert data == snapshot


class TestShiftErrors:
    def test_unknown_action_raises(self):
        with pytest.raises(ValueError):
            server._shift_pace_table(_sample_pace_table(3), "foo", seg_idx=0)


# ── Disk round-trip: _reindex_pace_table_on_disk ─────────────────


class TestReindexDisk:
    """Tests _reindex_pace_table_on_disk reads, shifts, writes correctly.

    Use monkeypatching of _pace_table_path to a tempfile so we don't
    touch the real pace_table.json.
    """

    @pytest.fixture
    def tmp_pace_table(self, tmp_path, monkeypatch):
        """Write a sample pace_table to a tempfile + redirect server."""
        p = tmp_path / "pace_table.json"
        with open(p, "w", encoding="utf-8") as f:
            json.dump(_sample_pace_table(5), f, ensure_ascii=False)
        monkeypatch.setattr(server, "_pace_table_path", lambda: p)
        return p

    def test_split_round_trip(self, tmp_pace_table):
        ok = server._reindex_pace_table_on_disk("split", seg_idx=2)
        assert ok is True
        with open(tmp_pace_table) as f:
            data = json.load(f)
        assert data["n_segments"] == 6
        # New seg 3 inherits seg 2's time (20.0)
        assert data["pace_table"]["3"] == 20.0

    def test_merge_round_trip(self, tmp_pace_table):
        ok = server._reindex_pace_table_on_disk("merge", seg_idx=1)
        assert ok is True
        with open(tmp_pace_table) as f:
            data = json.load(f)
        assert data["n_segments"] == 4
        # Old seg 2 dropped, old seg 3 → "2"
        assert "4" not in data["pace_table"]

    def test_missing_file_returns_false(self, tmp_path, monkeypatch):
        # Point to a nonexistent path
        p = tmp_path / "does-not-exist.json"
        monkeypatch.setattr(server, "_pace_table_path", lambda: p)
        ok = server._reindex_pace_table_on_disk("split", seg_idx=0)
        assert ok is False

    def test_malformed_file_returns_false(self, tmp_path, monkeypatch):
        p = tmp_path / "bad.json"
        p.write_text("{not json", encoding="utf-8")
        monkeypatch.setattr(server, "_pace_table_path", lambda: p)
        ok = server._reindex_pace_table_on_disk("split", seg_idx=0)
        assert ok is False

    def test_refreshes_in_memory_state(self, tmp_pace_table, monkeypatch):
        # Set state._pace_table to known stale dict
        server.state = server.AppState()
        server.state._pace_table = {0: 0.0, 1: 10.0, 2: 20.0, 3: 30.0, 4: 40.0}
        server._reindex_pace_table_on_disk("split", seg_idx=2)
        # State should now reflect the shift
        assert 5 in server.state._pace_table  # new last key after split
        assert server.state._pace_table[3] == 20.0  # new row inherits seg 2
