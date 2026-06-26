"""Step 6 tests — operator UI: expected-position indicator + rescue badge.

What Step 6 adds:
- New pure helper `_compute_expected_for_broadcast(state, now)` that
  returns the data the operator UI needs to render the "Expected: seg N"
  indicator. Non-mutating; mirrors the same live-vs-empirical logic
  used inside try_emergency_rescue but without firing the rescue.
- Extends the welcome WS payload to include rescue stats
  (_emergency_rescue_count, _last_emergency_rescue_at).
- Adds a periodic "type": "expected" WS broadcast (~every 2s) with
  the expected-seg + source + confidence, so the operator panel
  updates even during silence.
- operator.html updates:
  - new status-bar item "Expected" next to Position
  - tier stats counter extended with "Rescue : N"
  - transient B3 banner on rescue-mode subtitle broadcasts

What MUST NOT change:
- Steps 1-5b helpers (_compute_live_pace, _compute_empirical_expected_seg,
  _load_pace_table, try_emergency_rescue) all untouched
- find_match() / tier2_match() / tier2_match_in_range() untouched
- AppState fields and pipeline wiring unchanged
- Pure helper does NOT mutate state, NOT increment rescue counter
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import server  # noqa: E402


def _fresh_state():
    return server.AppState()


# ─── 1. _compute_expected_for_broadcast — pure helper for UI ─────────────

class TestComputeExpectedForBroadcast:
    """Pure helper. Returns a dict the operator UI consumes, or None
    when there's nothing meaningful to show (no anchor yet)."""

    def test_returns_none_before_show_started(self):
        s = _fresh_state()
        # No anchor → can't compute expected
        assert s.show_started_at is None
        result = server._compute_expected_for_broadcast(s, now=100.0)
        assert result is None

    def test_returns_live_when_live_pace_healthy(self):
        s = _fresh_state()
        s.show_started_at = 100.0
        s.show_start_seg = 0
        # Healthy pace history: 1 seg per 5s
        s._pace_history = [(100.0 + i * 5, i) for i in range(10)]
        s.segments = [server.Segment(id=str(i), fr=f"seg {i}", en=f"en {i}")
                       for i in range(200)]
        result = server._compute_expected_for_broadcast(s, now=147.0)
        assert result is not None
        assert result["expected_seg"] == 9  # 0 + 47*0.2 = 9.4 → 9
        assert result["pace_source"] == "live"
        assert 0.0 <= result["confidence"] <= 1.0
        assert result["confidence"] >= 0.5  # healthy pace

    def test_returns_empirical_when_live_stale(self):
        s = _fresh_state()
        s.show_started_at = 100.0
        s.show_start_seg = 0
        s._pace_history = [(100.0 + i * 5, i) for i in range(10)]
        s.segments = [server.Segment(id=str(i), fr=f"seg {i}", en=f"en {i}")
                       for i in range(200)]
        # Empirical table: 1 seg per 50s
        s._pace_table = {i: float(i * 50) for i in range(200)}
        # now=400 → live last entry at ts=145 → 255s stale → low conf
        result = server._compute_expected_for_broadcast(s, now=400.0)
        assert result is not None
        assert result["pace_source"] == "empirical"
        # elapsed=300s → expected_seg = 6 (300/50)
        assert result["expected_seg"] == 6
        assert result["confidence"] == server.EMERGENCY_EMPIRICAL_CONF

    def test_returns_dict_with_no_pace_when_neither_available(self):
        # Anchor set but neither live nor empirical can ground a rate
        s = _fresh_state()
        s.show_started_at = 100.0
        s.show_start_seg = 0
        s._pace_history = []  # no live data
        s._pace_table = None  # no empirical data
        s.segments = [server.Segment(id=str(i), fr=f"seg {i}", en=f"en {i}")
                       for i in range(200)]
        result = server._compute_expected_for_broadcast(s, now=200.0)
        # Anchor exists but no pace → return a dict with source=None and
        # confidence=0 so the UI can render "Expected: --" gracefully
        assert result is not None
        assert result["pace_source"] is None
        assert result["confidence"] == 0.0
        # expected_seg can be None or current_pos as a sane default
        assert result["expected_seg"] is None or result["expected_seg"] >= 0

    def test_includes_rescue_stats(self):
        s = _fresh_state()
        s.show_started_at = 100.0
        s.show_start_seg = 0
        s._pace_history = [(100.0 + i * 5, i) for i in range(10)]
        s.segments = [server.Segment(id=str(i), fr=f"seg {i}", en=f"en {i}")
                       for i in range(200)]
        s._emergency_rescue_count = 3
        s._last_emergency_rescue_at = 130.0
        result = server._compute_expected_for_broadcast(s, now=147.0)
        assert result["rescue_count"] == 3
        # last_rescue_age_s is seconds since last rescue
        assert result["last_rescue_age_s"] == pytest.approx(17.0, abs=0.01)

    def test_includes_no_last_rescue_when_never_fired(self):
        s = _fresh_state()
        s.show_started_at = 100.0
        s.show_start_seg = 0
        s._pace_history = [(100.0 + i * 5, i) for i in range(10)]
        s.segments = [server.Segment(id=str(i), fr=f"seg {i}", en=f"en {i}")
                       for i in range(200)]
        # _last_emergency_rescue_at default is None
        result = server._compute_expected_for_broadcast(s, now=147.0)
        assert result["rescue_count"] == 0
        assert result["last_rescue_age_s"] is None


# ─── 2. Purity — no state mutation ───────────────────────────────────────

class TestPurity:
    """The expected-broadcast helper is called every ~2 seconds. It MUST
    NOT mutate state — particularly, it must not increment the rescue
    counter, advance position, or modify _pace_history. Otherwise the
    operator UI would inadvertently corrupt the matching pipeline."""

    def test_does_not_mutate_pace_history(self):
        s = _fresh_state()
        s.show_started_at = 100.0
        s.show_start_seg = 0
        original = [(100.0 + i * 5, i) for i in range(10)]
        s._pace_history = list(original)
        s.segments = [server.Segment(id=str(i), fr=f"seg {i}", en=f"en {i}")
                       for i in range(200)]
        server._compute_expected_for_broadcast(s, now=147.0)
        assert s._pace_history == original

    def test_does_not_mutate_anchor(self):
        s = _fresh_state()
        s.show_started_at = 100.0
        s.show_start_seg = 0
        s._pace_history = [(100.0 + i * 5, i) for i in range(10)]
        s.segments = [server.Segment(id=str(i), fr=f"seg {i}", en=f"en {i}")
                       for i in range(200)]
        server._compute_expected_for_broadcast(s, now=147.0)
        assert s.show_started_at == 100.0
        assert s.show_start_seg == 0

    def test_does_not_increment_rescue_count(self):
        s = _fresh_state()
        s.show_started_at = 100.0
        s.show_start_seg = 0
        s._pace_history = [(100.0 + i * 5, i) for i in range(10)]
        s.segments = [server.Segment(id=str(i), fr=f"seg {i}", en=f"en {i}")
                       for i in range(200)]
        s._emergency_rescue_count = 5  # arbitrary starting value
        # Even if the helper internally mirrored try_emergency_rescue's
        # logic, it must not increment the counter.
        server._compute_expected_for_broadcast(s, now=147.0)
        assert s._emergency_rescue_count == 5

    def test_does_not_set_last_rescue_at(self):
        s = _fresh_state()
        s.show_started_at = 100.0
        s.show_start_seg = 0
        s._pace_history = [(100.0 + i * 5, i) for i in range(10)]
        s.segments = [server.Segment(id=str(i), fr=f"seg {i}", en=f"en {i}")
                       for i in range(200)]
        original = s._last_emergency_rescue_at
        server._compute_expected_for_broadcast(s, now=147.0)
        assert s._last_emergency_rescue_at == original


# ─── 3. expected_seg clamping ────────────────────────────────────────────

class TestExpectedSegClamping:
    """The operator UI shouldn't ever see an expected_seg outside the
    valid range [0, len(segments)-1]."""

    def test_clamped_to_last_seg_when_pace_overshoots(self):
        s = _fresh_state()
        s.show_started_at = 100.0
        s.show_start_seg = 0
        # Wildly fast pace: 50 segs/sec
        s._pace_history = [(100.0 + i * 0.1, i * 50) for i in range(10)]
        s.segments = [server.Segment(id=str(i), fr=f"seg {i}", en=f"en {i}")
                       for i in range(200)]
        # At now=110, elapsed=10s → expected ≈ 500. Clamp to 199.
        result = server._compute_expected_for_broadcast(s, now=110.0)
        assert result is not None
        if result.get("expected_seg") is not None:
            assert 0 <= result["expected_seg"] <= 199

    def test_clamped_to_zero_for_negative_extrapolation(self):
        s = _fresh_state()
        s.show_started_at = 200.0
        s.show_start_seg = 5
        # Fake pace history (placeholder for live_pace logic)
        s._pace_history = [(200.0 + i * 5, 5 + i) for i in range(10)]
        s.segments = [server.Segment(id=str(i), fr=f"seg {i}", en=f"en {i}")
                       for i in range(200)]
        # Query BEFORE the show started. Edge case the UI shouldn't
        # actually exercise (we wouldn't broadcast expected before
        # anchor) — but the helper should be safe.
        result = server._compute_expected_for_broadcast(s, now=199.0)
        # Either None (returned because it makes no sense) or a clamped
        # non-negative result.
        if result is not None and result.get("expected_seg") is not None:
            assert result["expected_seg"] >= 0


# ─── 4. Source-level wiring — operator.html + server periodic broadcast ──

class TestSourceWiring:
    """Verify the operator.html has the new UI hooks and server.py
    schedules the periodic 'expected' broadcast."""

    @pytest.fixture
    def operator_html(self):
        return (ROOT / "operator.html").read_text(encoding="utf-8")

    @pytest.fixture
    def server_src(self):
        return (ROOT / "server.py").read_text(encoding="utf-8")

    def test_operator_html_has_expected_status_item(self, operator_html):
        # New status-bar item id="status-expected"
        assert 'id="status-expected"' in operator_html, (
            "Expected: a status-bar item with id='status-expected' for the "
            "expected-position indicator"
        )

    def test_operator_html_handles_expected_message(self, operator_html):
        # JS handler for the new "expected" WS message type
        assert "'expected'" in operator_html or '"expected"' in operator_html, (
            "Expected: operator.html JS handles WS messages of type 'expected'"
        )

    def test_operator_html_extends_tier_stats_with_rescue(self, operator_html):
        # The bumpTierStats helper or its initial state must mention t3 / rescue
        assert (
            "t3" in operator_html
            or "rescue" in operator_html.lower()
            or "B3" in operator_html
        ), (
            "Expected: tier stats counter extended with rescue (B3) tracking"
        )

    def test_server_broadcasts_expected_periodically(self, server_src):
        # Server must broadcast type='expected' from the main loop tick
        assert '"type": "expected"' in server_src or "'type': 'expected'" in server_src, (
            "Expected: server periodically broadcasts a message of type 'expected' "
            "with the live/empirical pace data for the operator UI"
        )

    def test_server_helper_function_exists(self, server_src):
        # The function must be defined
        assert "def _compute_expected_for_broadcast" in server_src
