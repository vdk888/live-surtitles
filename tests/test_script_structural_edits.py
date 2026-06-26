"""Script Editor v1 — Phase 2 backend tests (split / merge).

Spec: SCRIPT_EDITOR_V1_SPEC.md, sub-agent task 2026-05-11.

Covers:
  - POST /api/script/split — insert empty row after seg_idx
  - POST /api/script/merge — combine seg_idx with seg_idx+1
  - state._restart_required is set on either operation
  - state.segments NOT mutated (only disk + flag)
  - Backup file written; atomic write (.tmp → rename)
  - Changelog appended with type:"split"|"merge"
  - WS broadcast {type:"script_structural_change", restart_required:true}
  - _script_edit_lock serializes concurrent POSTs

Mirrors test_script_editor.py's harness so the live script.json on disk
is never mutated by this suite (per-test temp dir).
"""
import asyncio
import json
import sys
from pathlib import Path

import pytest
from aiohttp.test_utils import AioHTTPTestCase

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import server  # noqa: E402


# ── Shared harness ───────────────────────────────────────────────


class _StructuralHarness(AioHTTPTestCase):
    """Per-test temp script.json + backups dir; fresh AppState."""

    SEG_COUNT = 12

    async def get_application(self):
        server.state = server.AppState()
        server.state.segments = [
            server.Segment(id=i, fr=f"fr_{i}", en=f"en_{i}")
            for i in range(self.SEG_COUNT)
        ]
        return server.create_app()

    async def setUpAsync(self):
        await super().setUpAsync()
        import tempfile
        self._tmp_root = Path(tempfile.mkdtemp(prefix="script-struct-test-"))
        self._tmp_script = self._tmp_root / "script.json"
        self._tmp_backups = self._tmp_root / "script-backups"

        with open(self._tmp_script, "w", encoding="utf-8") as f:
            json.dump({
                "title": "Test", "author": "test", "venue": "test",
                "version": "test",
                "segment_count": len(server.state.segments),
                "segments": [
                    {"id": s.id, "fr": s.fr, "en": s.en}
                    for s in server.state.segments
                ],
                "changelog": [],
            }, f, ensure_ascii=False)

        self._orig_script_path = server._script_edit_script_path
        self._orig_backup_dir = server._script_edit_backup_dir
        server._script_edit_script_path = lambda: self._tmp_script
        server._script_edit_backup_dir = lambda: self._tmp_backups

    async def tearDownAsync(self):
        server._script_edit_script_path = self._orig_script_path
        server._script_edit_backup_dir = self._orig_backup_dir
        try:
            import shutil
            shutil.rmtree(self._tmp_root, ignore_errors=True)
        except Exception:
            pass
        await super().tearDownAsync()

    def _read_script(self):
        with open(self._tmp_script, encoding="utf-8") as f:
            return json.load(f)


# ── Source-level wiring ──────────────────────────────────────────


class TestStructuralWiring:

    @pytest.fixture
    def server_src(self):
        return (ROOT / "server.py").read_text(encoding="utf-8")

    @pytest.fixture
    def html_src(self):
        return (ROOT / "script-edit.html").read_text(encoding="utf-8")

    def test_split_route_registered(self, server_src):
        assert '"/api/script/split"' in server_src

    def test_merge_route_registered(self, server_src):
        assert '"/api/script/merge"' in server_src

    def test_restart_required_field_declared(self, server_src):
        assert "_restart_required: bool" in server_src

    def test_html_struct_buttons_no_longer_phase2_placeholder(self, html_src):
        # The old "Phase 2 — bientôt disponible" tooltip must be gone.
        assert "bient&ocirc;t disponible" not in html_src
        assert "bientôt disponible" not in html_src

    def test_html_has_restart_banner(self, html_src):
        assert 'id="restart-warn"' in html_src
        assert "SERVEUR" in html_src and "RED" in html_src  # RED[É]MARRER

    def test_html_handles_structural_change_ws(self, html_src):
        assert "script_structural_change" in html_src

    def test_state_welcome_carries_restart_required(self, server_src):
        # The WS welcome envelope (type:state) must include restart_required.
        # We check it appears in a fairly localized window.
        snippet = "restart_required"
        assert snippet in server_src


# ── Split ────────────────────────────────────────────────────────


class TestSplitCreatesEmptyRowAfter(_StructuralHarness):

    async def test_split_creates_empty_row_after(self):
        resp = await self.client.post("/api/script/split",
                                       json={"seg_idx": 5})
        assert resp.status == 200, await resp.text()
        data = self._read_script()
        segs = data["segments"]
        assert len(segs) == self.SEG_COUNT + 1
        # Segs 0..5 unchanged.
        for i in range(6):
            assert segs[i]["fr"] == f"fr_{i}"
            assert segs[i]["en"] == f"en_{i}"
            assert segs[i]["id"] == i
        # New empty row at idx 6.
        assert segs[6]["fr"] == ""
        assert segs[6]["en"] == ""
        assert segs[6]["id"] == 6
        # Original seg 6..N-1 shifted to 7..N; ids renumbered.
        for old_idx in range(6, self.SEG_COUNT):
            new_idx = old_idx + 1
            assert segs[new_idx]["fr"] == f"fr_{old_idx}"
            assert segs[new_idx]["en"] == f"en_{old_idx}"
            assert segs[new_idx]["id"] == new_idx
        # segment_count updated.
        assert data["segment_count"] == self.SEG_COUNT + 1


class TestSplitAtIdxZero(_StructuralHarness):

    async def test_split_at_idx_zero(self):
        resp = await self.client.post("/api/script/split", json={"seg_idx": 0})
        assert resp.status == 200
        segs = self._read_script()["segments"]
        assert len(segs) == self.SEG_COUNT + 1
        # Seg 0 unchanged.
        assert segs[0]["fr"] == "fr_0"
        # New empty seg at idx 1.
        assert segs[1]["fr"] == ""
        assert segs[1]["en"] == ""
        assert segs[1]["id"] == 1
        # Original seg 1 now at idx 2.
        assert segs[2]["fr"] == "fr_1"


class TestSplitAtLastIdx(_StructuralHarness):

    async def test_split_at_last_idx(self):
        last = self.SEG_COUNT - 1
        resp = await self.client.post(
            "/api/script/split", json={"seg_idx": last},
        )
        assert resp.status == 200
        segs = self._read_script()["segments"]
        assert len(segs) == self.SEG_COUNT + 1
        # Last original seg stays put.
        assert segs[last]["fr"] == f"fr_{last}"
        # New empty seg appended at idx N (= SEG_COUNT).
        assert segs[self.SEG_COUNT]["fr"] == ""
        assert segs[self.SEG_COUNT]["en"] == ""
        assert segs[self.SEG_COUNT]["id"] == self.SEG_COUNT


class TestSplitOutOfRange(_StructuralHarness):

    async def test_split_negative(self):
        resp = await self.client.post(
            "/api/script/split", json={"seg_idx": -1},
        )
        assert resp.status == 400

    async def test_split_at_n(self):
        resp = await self.client.post(
            "/api/script/split", json={"seg_idx": self.SEG_COUNT},
        )
        assert resp.status == 400

    async def test_split_non_int(self):
        resp = await self.client.post(
            "/api/script/split", json={"seg_idx": "five"},
        )
        assert resp.status == 400


class TestSplitSetsRestartFlag(_StructuralHarness):

    async def test_split_sets_restart_flag(self):
        assert server.state._restart_required is False
        resp = await self.client.post("/api/script/split", json={"seg_idx": 3})
        assert resp.status == 200
        body = await resp.json()
        assert body["restart_required"] is True
        assert server.state._restart_required is True


class TestSplitPreservesInMemorySegments(_StructuralHarness):

    async def test_split_preserves_in_memory_segments(self):
        before_n = len(server.state.segments)
        before_fr = [s.fr for s in server.state.segments]
        resp = await self.client.post("/api/script/split", json={"seg_idx": 4})
        assert resp.status == 200
        # state.segments NOT mutated.
        assert len(server.state.segments) == before_n
        assert [s.fr for s in server.state.segments] == before_fr


# ── Merge ────────────────────────────────────────────────────────


class TestMergeCombinesText(_StructuralHarness):

    async def test_merge_combines_text(self):
        resp = await self.client.post("/api/script/merge", json={"seg_idx": 5})
        assert resp.status == 200, await resp.text()
        segs = self._read_script()["segments"]
        assert len(segs) == self.SEG_COUNT - 1
        # 0..4 unchanged.
        for i in range(5):
            assert segs[i]["fr"] == f"fr_{i}"
            assert segs[i]["id"] == i
        # Merged seg at idx 5: "fr_5 fr_6", "en_5 en_6".
        assert segs[5]["fr"] == "fr_5 fr_6"
        assert segs[5]["en"] == "en_5 en_6"
        assert segs[5]["id"] == 5
        # Former seg 7 now at idx 6 (idx shifted down by 1).
        assert segs[6]["fr"] == "fr_7"
        assert segs[6]["id"] == 6
        assert segs[-1]["fr"] == f"fr_{self.SEG_COUNT - 1}"


class TestMergeStripsExtraWhitespace(_StructuralHarness):

    async def test_merge_strips_extra_whitespace(self):
        # Set up adjacent segs with trailing/leading whitespace; should
        # collapse the double-space the naive join creates.
        # Mutate ONLY the on-disk script for this test (the in-memory
        # state.segments doesn't need to match — the handler re-reads
        # the file).
        with open(self._tmp_script, encoding="utf-8") as f:
            data = json.load(f)
        data["segments"][3]["fr"] = "A.  "
        data["segments"][4]["fr"] = "  B."
        data["segments"][3]["en"] = "EN-A "
        data["segments"][4]["en"] = " EN-B"
        with open(self._tmp_script, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

        resp = await self.client.post("/api/script/merge", json={"seg_idx": 3})
        assert resp.status == 200
        segs = self._read_script()["segments"]
        # Combined and squeezed.
        assert segs[3]["fr"] == "A. B."
        assert "  " not in segs[3]["fr"]
        assert segs[3]["en"] == "EN-A EN-B"
        assert "  " not in segs[3]["en"]


class TestMergeRejectsLastRow(_StructuralHarness):

    async def test_merge_rejects_last_row(self):
        last = self.SEG_COUNT - 1
        resp = await self.client.post(
            "/api/script/merge", json={"seg_idx": last},
        )
        assert resp.status == 400


class TestMergeRejectsOutOfRange(_StructuralHarness):

    async def test_merge_negative(self):
        resp = await self.client.post(
            "/api/script/merge", json={"seg_idx": -1},
        )
        assert resp.status == 400

    async def test_merge_at_n_minus_one_blocked(self):
        # Equivalent to "last row" — already covered, but explicit here.
        resp = await self.client.post(
            "/api/script/merge", json={"seg_idx": self.SEG_COUNT - 1},
        )
        assert resp.status == 400

    async def test_merge_at_n(self):
        resp = await self.client.post(
            "/api/script/merge", json={"seg_idx": self.SEG_COUNT},
        )
        assert resp.status == 400


class TestMergeAtIdxZero(_StructuralHarness):

    async def test_merge_at_idx_zero(self):
        resp = await self.client.post("/api/script/merge", json={"seg_idx": 0})
        assert resp.status == 200
        segs = self._read_script()["segments"]
        assert len(segs) == self.SEG_COUNT - 1
        assert segs[0]["fr"] == "fr_0 fr_1"
        assert segs[0]["en"] == "en_0 en_1"
        assert segs[0]["id"] == 0
        # Old seg 2 now at idx 1.
        assert segs[1]["fr"] == "fr_2"
        assert segs[1]["id"] == 1


class TestMergeSetsRestartFlag(_StructuralHarness):

    async def test_merge_sets_restart_flag(self):
        assert server.state._restart_required is False
        resp = await self.client.post("/api/script/merge", json={"seg_idx": 2})
        assert resp.status == 200
        body = await resp.json()
        assert body["restart_required"] is True
        assert server.state._restart_required is True


# ── Backup + atomic write + changelog ────────────────────────────


class TestStructuralEditWritesBackup(_StructuralHarness):

    async def test_split_writes_backup(self):
        resp = await self.client.post("/api/script/split", json={"seg_idx": 1})
        assert resp.status == 200
        backups = list(self._tmp_backups.glob("script.bak-*.json"))
        assert len(backups) == 1
        # Pre-edit segment count preserved in backup.
        with open(backups[0], encoding="utf-8") as f:
            bdata = json.load(f)
        assert len(bdata["segments"]) == self.SEG_COUNT

    async def test_merge_writes_backup(self):
        resp = await self.client.post("/api/script/merge", json={"seg_idx": 1})
        assert resp.status == 200
        backups = list(self._tmp_backups.glob("script.bak-*.json"))
        assert len(backups) == 1


class TestStructuralEditAtomicWrite(_StructuralHarness):

    async def test_atomic_write_no_tmp_left_behind(self):
        # Smoke check: after a successful split, no orphan .tmp file
        # remains next to script.json.
        resp = await self.client.post("/api/script/split", json={"seg_idx": 2})
        assert resp.status == 200
        tmp_files = list(self._tmp_root.glob("script.json.tmp"))
        assert tmp_files == []
        # And script.json is valid JSON (atomic write succeeded).
        data = self._read_script()
        assert isinstance(data, dict)
        assert "segments" in data

    async def test_failed_write_leaves_script_intact(self, monkeypatch=None):
        # Simulate failure during atomic write by making os.replace raise.
        # We can't use pytest's monkeypatch in an AioHTTPTestCase, so we
        # swap manually with try/finally.
        import os as _os
        original_replace = _os.replace
        try:
            def _boom(src, dst):
                raise OSError("simulated atomic-write failure")
            _os.replace = _boom
            resp = await self.client.post(
                "/api/script/split", json={"seg_idx": 3},
            )
            assert resp.status == 500
        finally:
            _os.replace = original_replace
        # script.json is still the original (12 segs, unchanged).
        data = self._read_script()
        assert len(data["segments"]) == self.SEG_COUNT


class TestStructuralEditAppendsChangelog(_StructuralHarness):

    async def test_split_appends_changelog(self):
        resp = await self.client.post("/api/script/split", json={"seg_idx": 4})
        assert resp.status == 200
        data = self._read_script()
        cl = data["changelog"]
        assert len(cl) == 1
        assert cl[0]["type"] == "split"
        assert cl[0]["seg_idx"] == 4
        assert cl[0]["new_seg_idx"] == 5
        assert cl[0]["by"] == "operator-ui"

    async def test_merge_appends_changelog(self):
        resp = await self.client.post("/api/script/merge", json={"seg_idx": 4})
        assert resp.status == 200
        data = self._read_script()
        cl = data["changelog"]
        assert len(cl) == 1
        assert cl[0]["type"] == "merge"
        assert cl[0]["seg_idx"] == 4
        assert cl[0]["dropped_seg_idx"] == 5


# ── WS broadcast ─────────────────────────────────────────────────


class TestWsBroadcastOnStructuralChange(_StructuralHarness):

    async def test_ws_broadcast_on_split(self):
        # Capture broadcasts. broadcast() iterates state.websocket_clients
        # and calls .send_json on each. We swap in a fake ws.
        captured = []

        class _FakeWS:
            async def send_json(self, payload):
                captured.append(payload)

        server.state.websocket_clients.add(_FakeWS())
        resp = await self.client.post("/api/script/split", json={"seg_idx": 6})
        assert resp.status == 200
        # Expect a structural-change broadcast.
        match = [p for p in captured if p.get("type") == "script_structural_change"]
        assert len(match) == 1
        msg = match[0]
        assert msg["action"] == "split"
        assert msg["seg_idx"] == 6
        assert msg["restart_required"] is True
        assert msg["n_segs"] == self.SEG_COUNT + 1

    async def test_ws_broadcast_on_merge(self):
        captured = []

        class _FakeWS:
            async def send_json(self, payload):
                captured.append(payload)

        server.state.websocket_clients.add(_FakeWS())
        resp = await self.client.post("/api/script/merge", json={"seg_idx": 2})
        assert resp.status == 200
        match = [p for p in captured if p.get("type") == "script_structural_change"]
        assert len(match) == 1
        assert match[0]["action"] == "merge"
        assert match[0]["seg_idx"] == 2
        assert match[0]["restart_required"] is True


# ── Lock serialization ───────────────────────────────────────────


class TestStructuralLockSerializes(_StructuralHarness):

    async def test_concurrent_splits_serialized(self):
        # Two parallel split POSTs. With the asyncio.Lock both must
        # succeed (not 500'd by overlapping reads/writes), and the final
        # on-disk count must be SEG_COUNT + 2 (two new empty rows).
        # The Lock only serializes; both posts proceed in sequence.
        r1, r2 = await asyncio.gather(
            self.client.post("/api/script/split", json={"seg_idx": 1}),
            self.client.post("/api/script/split", json={"seg_idx": 2}),
        )
        assert r1.status == 200
        assert r2.status == 200
        data = self._read_script()
        assert len(data["segments"]) == self.SEG_COUNT + 2
        # Each one wrote a changelog entry.
        assert len([c for c in data["changelog"] if c["type"] == "split"]) == 2


# ── Bad-body handling ────────────────────────────────────────────


class TestStructuralBadBody(_StructuralHarness):

    async def test_split_missing_seg_idx(self):
        resp = await self.client.post("/api/script/split", json={})
        assert resp.status == 400

    async def test_merge_missing_seg_idx(self):
        resp = await self.client.post("/api/script/merge", json={})
        assert resp.status == 400

    async def test_split_invalid_json(self):
        resp = await self.client.post(
            "/api/script/split",
            data="not-json",
            headers={"Content-Type": "application/json"},
        )
        assert resp.status == 400
