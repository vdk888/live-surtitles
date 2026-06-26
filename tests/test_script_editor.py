"""Script Editor v1 — Phase 1 backend tests.

Spec: SCRIPT_EDITOR_V1_SPEC.md.

Covers the POST /api/script/edit endpoint:
  - Source-level wiring (route registered)
  - Validation (seg_idx bounds, text length, empty text)
  - Atomic disk write
  - Backup creation + rotation (keep 5 newest)
  - In-memory state.segments mutation
  - Response shape (saved count, backup filename)

The aiohttp test harness mirrors test_cockpit_t5_rest.py — fresh
AppState per test so the live in-memory script.json + state aren't
touched.

The tests redirect _script_edit_script_path / _script_edit_backup_dir
to a per-test temp dir via monkeypatch, so the live script.json on
disk (which the running production server is reading) is NEVER
mutated by the suite.
"""
import json
import sys
from pathlib import Path

import pytest
from aiohttp.test_utils import AioHTTPTestCase

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import server  # noqa: E402


# ── Source-level wiring ──────────────────────────────────────────


class TestSourceWiring:

    @pytest.fixture
    def server_src(self):
        return (ROOT / "server.py").read_text(encoding="utf-8")

    @pytest.fixture
    def operator_html(self):
        return (ROOT / "operator.html").read_text(encoding="utf-8")

    def test_script_edit_route_registered(self, server_src):
        # Both /script-edit and /script-edit.html must register.
        assert '"/script-edit"' in server_src, \
            "Missing /script-edit route registration"
        assert '"/script-edit.html"' in server_src, \
            "Missing /script-edit.html route registration"

    def test_edit_api_route_registered(self, server_src):
        assert '"/api/script/edit"' in server_src, \
            "Missing /api/script/edit POST route"

    def test_operator_html_has_modifier_link(self, operator_html):
        # Visible link in the operator top bar.
        assert "Modifier script" in operator_html, \
            "operator.html missing 'Modifier script' link"
        assert "/script-edit" in operator_html, \
            "operator.html missing /script-edit href"


# ── Endpoint behavior (full aiohttp harness) ──────────────────────


class _ScriptEditHarness(AioHTTPTestCase):
    """Spins up create_app() with isolated script + backup paths.

    Each test gets a fresh AppState + a temp dir that the script-edit
    handler reads from / writes to. The live script.json on disk is
    never touched.
    """

    async def get_application(self):
        # Fresh state — small fake script with 5 segments.
        server.state = server.AppState()
        server.state.segments = [
            server.Segment(id=i, fr=f"fr_{i}", en=f"en_{i}")
            for i in range(5)
        ]
        # Build temp dir for this test's script.json + backups.
        # AioHTTPTestCase doesn't expose tmp_path, so use tmpdir
        # under pytest's per-test workspace via a class attribute
        # set in setUp.
        return server.create_app()

    async def setUpAsync(self):
        await super().setUpAsync()
        # Per-test temp paths. We use a private dir under the project
        # tree so we don't leak into /tmp on test failure (cleanup in
        # tearDownAsync).
        import tempfile
        self._tmp_root = Path(tempfile.mkdtemp(prefix="script-edit-test-"))
        self._tmp_script = self._tmp_root / "script.json"
        self._tmp_backups = self._tmp_root / "script-backups"

        # Seed the temp script.json with current segments — same shape
        # as the real script (top-level keys preserved).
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

        # Redirect the handler's path indirections to our temp paths.
        self._orig_script_path = server._script_edit_script_path
        self._orig_backup_dir = server._script_edit_backup_dir
        server._script_edit_script_path = lambda: self._tmp_script
        server._script_edit_backup_dir = lambda: self._tmp_backups

    async def tearDownAsync(self):
        # Restore originals so other test modules see the live paths.
        server._script_edit_script_path = self._orig_script_path
        server._script_edit_backup_dir = self._orig_backup_dir
        try:
            import shutil
            shutil.rmtree(self._tmp_root, ignore_errors=True)
        except Exception:
            pass
        await super().tearDownAsync()


class TestEditApiWritesToDisk(_ScriptEditHarness):

    async def test_edits_api_writes_to_disk(self):
        resp = await self.client.post(
            "/api/script/edit",
            json={"edits": [
                {"seg_idx": 1, "fr": "nouveau FR 1", "en": "new EN 1"},
                {"seg_idx": 3, "fr": "nouveau FR 3", "en": "new EN 3"},
            ]},
        )
        assert resp.status == 200
        # Verify on-disk script.json reflects the edits.
        with open(self._tmp_script, encoding="utf-8") as f:
            data = json.load(f)
        assert data["segments"][1]["fr"] == "nouveau FR 1"
        assert data["segments"][1]["en"] == "new EN 1"
        assert data["segments"][3]["fr"] == "nouveau FR 3"
        assert data["segments"][3]["en"] == "new EN 3"
        # Untouched segments must be untouched.
        assert data["segments"][0]["fr"] == "fr_0"
        assert data["segments"][2]["fr"] == "fr_2"
        # Top-level keys preserved.
        assert data["title"] == "Test"
        assert data["author"] == "test"
        assert data["version"] == "test"


class TestEditApiCreatesBackup(_ScriptEditHarness):

    async def test_edits_api_creates_backup(self):
        resp = await self.client.post(
            "/api/script/edit",
            json={"edits": [
                {"seg_idx": 0, "fr": "edit", "en": "edit"},
            ]},
        )
        assert resp.status == 200
        backups = list(self._tmp_backups.glob("script.bak-*.json"))
        assert len(backups) == 1, \
            f"Expected exactly 1 backup file, found {len(backups)}"
        # Backup content == pre-edit script (i.e. fr_0 / en_0).
        with open(backups[0], encoding="utf-8") as f:
            backup_data = json.load(f)
        assert backup_data["segments"][0]["fr"] == "fr_0"
        assert backup_data["segments"][0]["en"] == "en_0"


class TestEditApiReturnsBackupFilename(_ScriptEditHarness):

    async def test_edits_api_returns_backup_filename(self):
        resp = await self.client.post(
            "/api/script/edit",
            json={"edits": [
                {"seg_idx": 0, "fr": "x", "en": "y"},
            ]},
        )
        assert resp.status == 200
        body = await resp.json()
        assert body["saved"] == 1
        assert "backup" in body
        assert body["backup"].startswith("script.bak-")
        assert body["backup"].endswith(".json")
        assert body["warnings"] == []


class TestEditApiRotatesBackupsAt5(_ScriptEditHarness):

    async def test_edits_api_rotates_backups_at_5(self):
        # The endpoint's timestamp suffix has 1-second resolution, so
        # 6 fast saves can collide on the same filename and overwrite.
        # We exercise the rotation logic directly by:
        #   1) creating 6 distinct backup files in the temp dir
        #   2) calling the rotation helper
        #   3) asserting only 5 newest survive
        # AND we also POST one real edit to confirm the endpoint wires
        # rotation in (i.e. doesn't skip _script_edit_rotate_backups).
        import time
        import os

        self._tmp_backups.mkdir(parents=True, exist_ok=True)
        # Create 6 distinct backup files with strictly ordered mtimes.
        for i in range(6):
            p = self._tmp_backups / f"script.bak-2026-05-09_18-36-{i:02d}.json"
            p.write_text("{}", encoding="utf-8")
            # Set mtime explicitly so the newest-5 ranking is stable.
            t = time.time() + i * 10
            os.utime(str(p), (t, t))
        # Sanity: 6 files present.
        assert len(list(self._tmp_backups.glob("script.bak-*.json"))) == 6
        # Trigger the rotation via a real save (which itself adds one
        # MORE backup, then rotates → keep 5).
        resp = await self.client.post(
            "/api/script/edit",
            json={"edits": [
                {"seg_idx": 0, "fr": "v_rot", "en": "v_rot"},
            ]},
        )
        assert resp.status == 200
        backups = sorted(
            self._tmp_backups.glob("script.bak-*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        assert len(backups) == 5, \
            f"After save+rotate, expected 5 newest backups, got {len(backups)}"

    async def test_rotate_helper_keeps_newest_n(self):
        # Direct unit test of the pure rotation helper.
        import time
        import os

        self._tmp_backups.mkdir(parents=True, exist_ok=True)
        for i in range(8):
            p = self._tmp_backups / f"script.bak-fake-{i:02d}.json"
            p.write_text("{}", encoding="utf-8")
            t = time.time() + i * 10
            os.utime(str(p), (t, t))
        server._script_edit_rotate_backups(self._tmp_backups, keep=5)
        remaining = sorted(self._tmp_backups.glob("script.bak-*.json"))
        assert len(remaining) == 5
        # The 5 with largest indices (newest mtime) must survive.
        names = {p.name for p in remaining}
        for i in range(3, 8):
            assert f"script.bak-fake-{i:02d}.json" in names


class TestEditApiValidatesSegIdxBounds(_ScriptEditHarness):

    async def test_edits_api_rejects_negative_seg_idx(self):
        resp = await self.client.post(
            "/api/script/edit",
            json={"edits": [{"seg_idx": -1, "fr": "x", "en": "y"}]},
        )
        assert resp.status == 400

    async def test_edits_api_rejects_out_of_range_seg_idx(self):
        resp = await self.client.post(
            "/api/script/edit",
            json={"edits": [{"seg_idx": 999, "fr": "x", "en": "y"}]},
        )
        assert resp.status == 400


class TestEditApiValidatesTextLength(_ScriptEditHarness):

    async def test_edits_api_rejects_oversize_fr(self):
        big = "x" * 5500
        resp = await self.client.post(
            "/api/script/edit",
            json={"edits": [{"seg_idx": 0, "fr": big, "en": "y"}]},
        )
        assert resp.status == 400

    async def test_edits_api_rejects_oversize_en(self):
        big = "y" * 5500
        resp = await self.client.post(
            "/api/script/edit",
            json={"edits": [{"seg_idx": 0, "fr": "x", "en": big}]},
        )
        assert resp.status == 400


class TestEditApiValidatesEmptyText(_ScriptEditHarness):

    async def test_edits_api_rejects_empty_fr(self):
        resp = await self.client.post(
            "/api/script/edit",
            json={"edits": [{"seg_idx": 0, "fr": "   ", "en": "y"}]},
        )
        assert resp.status == 400

    async def test_edits_api_rejects_empty_en(self):
        resp = await self.client.post(
            "/api/script/edit",
            json={"edits": [{"seg_idx": 0, "fr": "x", "en": ""}]},
        )
        assert resp.status == 400


class TestEditApiUpdatesStateSegments(_ScriptEditHarness):

    async def test_edits_api_updates_state_segments(self):
        # Pre-condition: in-memory segs have the seed values.
        assert server.state.segments[2].fr == "fr_2"
        assert server.state.segments[2].en == "en_2"
        resp = await self.client.post(
            "/api/script/edit",
            json={"edits": [
                {"seg_idx": 2, "fr": "MUTATED FR",
                 "en": "MUTATED EN"},
            ]},
        )
        assert resp.status == 200
        # In-memory mutation visible immediately.
        assert server.state.segments[2].fr == "MUTATED FR"
        assert server.state.segments[2].en == "MUTATED EN"
        # Cached fr_lower / fr_tokens recomputed.
        assert server.state.segments[2].fr_lower == "mutated fr"
        assert "mutated" in server.state.segments[2].fr_tokens

    async def test_edits_api_atomic_no_partial_mutation_on_error(self):
        # One valid edit + one invalid (seg_idx out of range) → 400,
        # and NEITHER edit must be applied (atomic semantics).
        resp = await self.client.post(
            "/api/script/edit",
            json={"edits": [
                {"seg_idx": 0, "fr": "should-not-stick",
                 "en": "should-not-stick"},
                {"seg_idx": 999, "fr": "x", "en": "y"},
            ]},
        )
        assert resp.status == 400
        # Original in-memory value preserved.
        assert server.state.segments[0].fr == "fr_0"
        # On-disk script unchanged.
        with open(self._tmp_script, encoding="utf-8") as f:
            data = json.load(f)
        assert data["segments"][0]["fr"] == "fr_0"


class TestEditApiBadBody(_ScriptEditHarness):

    async def test_rejects_missing_edits(self):
        resp = await self.client.post("/api/script/edit", json={})
        assert resp.status == 400

    async def test_rejects_empty_edits_list(self):
        resp = await self.client.post(
            "/api/script/edit", json={"edits": []},
        )
        assert resp.status == 400

    async def test_rejects_duplicate_seg_idx(self):
        resp = await self.client.post(
            "/api/script/edit",
            json={"edits": [
                {"seg_idx": 0, "fr": "a", "en": "b"},
                {"seg_idx": 0, "fr": "c", "en": "d"},
            ]},
        )
        assert resp.status == 400
