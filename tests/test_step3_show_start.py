"""Step 3 tests — show-start detection + pace-history buffer.

What Step 3 does:
- Adds `_maybe_mark_show_started(state)` helper that runs the heuristic
- Adds `_record_match_for_pace(state, ts, idx)` that appends to _pace_history
  (capped at PACE_HISTORY_MAX_ENTRIES) and triggers detection
- Wires `_record_match_for_pace` into both Tier 1 match-success paths
  (FAST_ADVANCE branch + normal branch)
- Adds `state._pace_history = []` to the goto handler (manual leap
  invalidates pace buffer)

Heuristic (all must hold):
  1. show_started_at is None
  2. _pace_history has ≥ 5 entries
  3. recent[0] seg_idx ≤ 2 (started near beginning)
  4. recent entries monotonically non-decreasing seg_idx
  5. recent time-span ≤ 5 minutes

What MUST NOT change:
- Tier 2 leaps and manual gotos do NOT feed _pace_history (Tier 2 leaps
  would skew the pace estimate; gotos invalidate it entirely)
- find_match() is untouched
- The match-success ordering (broadcast → log_entries.append → log.info)
  is preserved; we only inject _record_match_for_pace BEFORE the log line
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

# Lazy import — server.py is heavy. The conftest already adds ROOT to
# sys.path so this works.
import server  # noqa: E402


def _fresh_state():
    """Return a fresh AppState with show-start fields cleared.

    The module-level `server.state` is shared and mutated by other tests,
    so we instantiate a new one for each test instead of fighting it.
    """
    return server.AppState()


# ─── 1. Pure detection logic — _maybe_mark_show_started ──────────────────

class TestMaybeMarkShowStarted:

    def test_returns_false_if_already_started(self):
        s = _fresh_state()
        s.show_started_at = 1000.0  # already set
        s.show_start_seg = 0
        # Even with a perfect history, second call must be no-op
        s._pace_history = [(1000.0, 0), (1010.0, 1), (1020.0, 2),
                            (1030.0, 3), (1040.0, 4)]
        result = server._maybe_mark_show_started(s)
        assert result is False
        assert s.show_started_at == 1000.0  # unchanged

    def test_returns_false_if_history_too_short(self):
        s = _fresh_state()
        s._pace_history = [(1.0, 0), (2.0, 1)]  # only 2 entries
        result = server._maybe_mark_show_started(s)
        assert result is False
        assert s.show_started_at is None

    def test_returns_false_if_first_seg_too_high(self):
        # Operator restarted server mid-show; first match lands at seg 50.
        # Heuristic rejects — not a fresh show start.
        s = _fresh_state()
        s._pace_history = [(1.0, 50), (2.0, 51), (3.0, 52),
                            (4.0, 53), (5.0, 54)]
        result = server._maybe_mark_show_started(s)
        assert result is False
        assert s.show_started_at is None

    def test_returns_false_if_segments_decrease(self):
        # Operator goto'd backward mid-test, seg sequence not monotonic.
        # (Note: actual goto would clear _pace_history, but the heuristic
        # itself must guard against any non-monotonic history regardless.)
        s = _fresh_state()
        s._pace_history = [(1.0, 0), (2.0, 1), (3.0, 5),
                            (4.0, 4), (5.0, 6)]  # 5 → 4 backward
        result = server._maybe_mark_show_started(s)
        assert result is False
        assert s.show_started_at is None

    def test_returns_false_if_time_window_too_long(self):
        # Sparse rehearsal: matches spanning over the 5-min cluster cap.
        # Use SHOW_START_MIN_MATCHES entries so the test scales with the
        # constant. Make first->last ts span > 300s to trigger reject.
        n = server.SHOW_START_MIN_MATCHES
        s = _fresh_state()
        s._pace_history = [(60.0 * i + (400.0 if i == n - 1 else 0), i)
                            for i in range(n)]
        # Last entry pushed to 60*(n-1) + 400 to force span > 300
        result = server._maybe_mark_show_started(s)
        assert result is False
        assert s.show_started_at is None

    def test_fires_on_clean_start(self):
        # Real show start: SHOW_START_MIN_MATCHES matches, started at seg 0,
        # monotonic, tight window.
        n = server.SHOW_START_MIN_MATCHES
        s = _fresh_state()
        s._pace_history = [(100.0 + 15.0 * i, i) for i in range(n)]
        result = server._maybe_mark_show_started(s)
        assert result is True
        assert s.show_started_at == 100.0
        assert s.show_start_seg == 0

    def test_fires_when_first_seg_is_2(self):
        # Show start where first match was at seg 2.
        n = server.SHOW_START_MIN_MATCHES
        s = _fresh_state()
        s._pace_history = [(10.0 * i, 2 + i) for i in range(n)]
        result = server._maybe_mark_show_started(s)
        assert result is True
        assert s.show_start_seg == 2

    def test_fires_when_first_seg_is_3_does_not(self):
        # First seg 3 is just over the SHOW_START_MAX_FIRST_SEG=2 cap.
        n = server.SHOW_START_MIN_MATCHES
        s = _fresh_state()
        s._pace_history = [(10.0 * i, 3 + i) for i in range(n)]
        result = server._maybe_mark_show_started(s)
        assert result is False

    def test_uses_only_last_n_entries(self):
        # If the buffer has 10 entries, only the last SHOW_START_MIN_MATCHES
        # (the most recent run) are considered. So an old test sequence at
        # the start doesn't poison detection of a real show start later.
        n = server.SHOW_START_MIN_MATCHES
        s = _fresh_state()
        # Old test sequence: 3 unrelated entries at high seg_idx
        old = [(0.0, 100), (5.0, 101), (10.0, 102)]
        # Real show start: last n entries starting at seg 0
        recent = [(200.0 + 15.0 * i, i) for i in range(n)]
        s._pace_history = old + recent
        result = server._maybe_mark_show_started(s)
        assert result is True
        # The anchor must come from the LAST n, not the first
        assert s.show_started_at == 200.0
        assert s.show_start_seg == 0

    def test_idempotent_after_firing(self):
        s = _fresh_state()
        s._pace_history = [(100.0, 0), (115.0, 1), (130.0, 2),
                            (145.0, 3), (160.0, 4)]
        # First call fires
        first = server._maybe_mark_show_started(s)
        assert first is True
        anchor_ts = s.show_started_at
        anchor_seg = s.show_start_seg
        # Append more entries — second call should NOT change the anchor
        s._pace_history.append((200.0, 10))
        s._pace_history.append((220.0, 12))
        second = server._maybe_mark_show_started(s)
        assert second is False
        assert s.show_started_at == anchor_ts
        assert s.show_start_seg == anchor_seg


# ─── 2. _record_match_for_pace — append, cap, trigger detection ──────────

class TestRecordMatchForPace:

    def test_appends_entry(self):
        s = _fresh_state()
        server._record_match_for_pace(s, 100.0, 5)
        assert s._pace_history == [(100.0, 5)]

    def test_caps_at_max_entries(self):
        s = _fresh_state()
        # Append more than the cap
        cap = server.PACE_HISTORY_MAX_ENTRIES
        for i in range(cap + 10):
            server._record_match_for_pace(s, float(i), i)
        # Should be capped to exactly `cap` entries
        assert len(s._pace_history) == cap
        # Oldest entries dropped — the cap retains the TAIL
        assert s._pace_history[-1] == (float(cap + 9), cap + 9)
        # The earliest kept entry should have idx >= 10 (we dropped 0-9)
        assert s._pace_history[0][1] >= 10

    def test_triggers_show_start_detection(self):
        # Simulate a real show start: 5 matches at seg 0..4 within tight window
        s = _fresh_state()
        for i in range(5):
            server._record_match_for_pace(s, 100.0 + i * 10, i)
        assert s.show_started_at == 100.0
        assert s.show_start_seg == 0


# ─── 3. Source-level wiring guards ───────────────────────────────────────

class TestSourceWiring:
    """Verify the helpers are wired into the matching pipeline at both
    Tier 1 success branches AND that the goto handler clears the buffer."""

    @pytest.fixture
    def server_src(self):
        return (ROOT / "server.py").read_text(encoding="utf-8")

    def test_record_match_called_in_tier1_paths(self, server_src):
        # There are TWO Tier 1 match-success paths (FAST_ADVANCE branch + the
        # normal else branch). Both must record the match. We expect ≥ 2 calls.
        count = server_src.count("_record_match_for_pace(state, now, idx)")
        assert count >= 2, (
            f"Expected ≥ 2 calls to _record_match_for_pace in Tier 1 success "
            f"paths, found {count}. Both FAST_ADVANCE and normal branches "
            f"must record."
        )

    def test_record_match_NOT_called_in_tier2_path(self, server_src):
        # Tier 2 success path is identifiable by `MATCH [B2-semantic]`.
        # _record_match_for_pace must NOT appear in the Tier 2 branch — Tier 2
        # leaps are rescue moves and would skew pace.
        # Find Tier 2 block: from "Tier 2: semantic fallback" comment to the
        # "MATCH [B2-semantic]" log line. Within that range, no record call.
        start = server_src.find("# ── Tier 2: semantic fallback")
        end = server_src.find('MATCH [B2-semantic]', start)
        assert start > 0 and end > start, "Couldn't locate Tier 2 block"
        tier2_block = server_src[start:end]
        assert "_record_match_for_pace" not in tier2_block, (
            "Tier 2 branch must NOT call _record_match_for_pace — leaps "
            "would distort pace estimation."
        )

    def test_goto_handler_clears_pace_history(self, server_src):
        # Find the goto block (between `elif action == "goto":` and the next
        # `elif action ==`)
        marker = 'elif action == "goto":'
        idx = server_src.find(marker)
        assert idx >= 0
        rest = server_src[idx:]
        next_handler = rest.find('elif action == "', len(marker))
        assert next_handler > 0
        goto_block = rest[:next_handler]
        assert "state._pace_history = []" in goto_block, (
            "goto handler must clear _pace_history — leap is not honest "
            "forward progress."
        )

    def test_goto_handler_clears_show_started_at_only_for_idx_zero(self, server_src):
        # 2026-05-11 (Joris): GOTO 0 is now a special case that resets
        # to PRE-SHOW state (show_started_at cleared). Mid-show GOTO N
        # (N > 0) must still anchor the clock — original Step 5 design
        # point preserved for that branch.
        marker = 'elif action == "goto":'
        idx = server_src.find(marker)
        rest = server_src[idx:]
        next_handler = rest.find('elif action == "', len(marker))
        goto_block = rest[:next_handler]
        # The GOTO 0 special case must clear show_started_at:
        assert "state.show_started_at = None" in goto_block, (
            "goto handler must clear show_started_at for the idx==0 "
            "branch (pre-show state)."
        )
        # And it must be gated on `if idx == 0` — not done unconditionally:
        assert "if idx == 0" in goto_block, (
            "show_started_at clearing must be inside `if idx == 0:` — "
            "mid-show GOTO N (N>0) still anchors the clock."
        )


# ─── 4. Detection constants are sane ─────────────────────────────────────

class TestConstants:
    def test_min_matches_is_3(self):
        # Lowered from 5 to 3 on 2026-05-05 evening per Joris — 5 was
        # too strict, rarely fired in dev/rehearsal because matcher is
        # hot-cold at start. 3 mirrors the Tier 2 gate.
        assert server.SHOW_START_MIN_MATCHES == 3

    def test_max_first_seg_is_2(self):
        assert server.SHOW_START_MAX_FIRST_SEG == 2

    def test_max_window_is_300(self):
        assert server.SHOW_START_MAX_WINDOW_S == 300.0

    def test_pace_history_cap_is_60(self):
        # 60 entries ≈ 7.5 min at typical 8 segs/min — long enough for a stable
        # rolling pace estimate, short enough that the rate adapts to the
        # current scene.
        assert server.PACE_HISTORY_MAX_ENTRIES == 60
