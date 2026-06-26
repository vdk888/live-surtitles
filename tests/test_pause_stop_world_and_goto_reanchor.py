"""Pause = stop-the-world + GOTO re-anchors show clock.

Joris's spec (2026-05-06):
  1. Pause must freeze the projection. On resume, expected_seg must
     pick up exactly where it was at pause time — not jumped forward
     by the pause duration. Implementation: handle_operator_command's
     pause branch shifts monotonic anchors forward by pause-delta on
     resume.

  2. Manual GOTO N must re-anchor the show clock (`show_started_at`)
     so the cockpit timer reads the elapsed-time pace_table[N] would
     show for a normally-paced run. GOTO 0 → clock back to 00:00.
"""
import time
from pathlib import Path

import pytest

import sys
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import server  # noqa: E402


def _fresh_state_with_pace_table(pace_table=None):
    s = server.AppState()
    # A minimal segments list so handle_operator_command's goto branch
    # doesn't bail on the bounds check.
    from server import Segment
    s.segments = [
        Segment(id=i, en=f"line {i}", fr=f"ligne {i}",
                hold_duration_seconds=2.0)
        for i in range(200)
    ]
    s.current_pos = 0
    if pace_table:
        s._pace_table = dict(pace_table)
    return s


# ─── Test 1: pause shifts monotonic anchors on resume ──────────────


class TestPauseStopWorld:

    def test_resume_shifts_show_started_at(self, monkeypatch):
        s = _fresh_state_with_pace_table()
        # Inject our state singleton so handle_operator_command sees it
        monkeypatch.setattr(server, "state", s)

        # Simulate a show that's been running for 60s (show clock = 60s)
        t0 = 1000.0
        s.show_started_at = t0
        # Advance the monotonic clock to t0 + 60 (clock = 60s)
        monkeypatch.setattr(server.time, "monotonic", lambda: t0 + 60)

        # Pause click (false → true)
        server.handle_operator_command({"action": "pause"})
        assert s.paused is True
        assert s._paused_at == t0 + 60

        # Time advances 10 seconds during pause
        monkeypatch.setattr(server.time, "monotonic", lambda: t0 + 70)

        # Pause click again (true → false)
        server.handle_operator_command({"action": "pause"})
        assert s.paused is False
        assert s._paused_at is None
        # show_started_at should have shifted forward by 10s
        # (1000 → 1010), so elapsed-since-show-start is still 60s when
        # measured at t0+70.
        assert s.show_started_at == pytest.approx(t0 + 10)
        # Sanity: show clock at t0+70 = (t0+70) - (t0+10) = 60s — same
        # as before pause. Pause window is invisible.
        elapsed_at_resume = (t0 + 70) - s.show_started_at
        assert elapsed_at_resume == pytest.approx(60.0)

    def test_resume_shifts_projection_anchor(self, monkeypatch):
        s = _fresh_state_with_pace_table()
        monkeypatch.setattr(server, "state", s)
        t0 = 1000.0
        s._projection_anchor_at = t0 + 30
        s._projection_anchor_seg = 25

        monkeypatch.setattr(server.time, "monotonic", lambda: t0 + 60)
        server.handle_operator_command({"action": "pause"})
        # 8 seconds of pause
        monkeypatch.setattr(server.time, "monotonic", lambda: t0 + 68)
        server.handle_operator_command({"action": "pause"})

        # _projection_anchor_at shifted by 8s
        assert s._projection_anchor_at == pytest.approx(t0 + 38)
        # seg unchanged (it's a position, not a time)
        assert s._projection_anchor_seg == 25

    def test_resume_shifts_last_match_ts(self, monkeypatch):
        s = _fresh_state_with_pace_table()
        monkeypatch.setattr(server, "state", s)
        t0 = 1000.0
        s.last_match_ts = t0 + 40

        monkeypatch.setattr(server.time, "monotonic", lambda: t0 + 60)
        server.handle_operator_command({"action": "pause"})
        monkeypatch.setattr(server.time, "monotonic", lambda: t0 + 65)
        server.handle_operator_command({"action": "pause"})

        # last_match_ts shifted by 5s
        assert s.last_match_ts == pytest.approx(t0 + 45)

    def test_resume_with_zero_pause_duration_is_safe(self, monkeypatch):
        s = _fresh_state_with_pace_table()
        monkeypatch.setattr(server, "state", s)
        t0 = 1000.0
        s.show_started_at = t0
        monkeypatch.setattr(server.time, "monotonic", lambda: t0 + 60)
        server.handle_operator_command({"action": "pause"})
        # No time advance, immediate unpause
        server.handle_operator_command({"action": "pause"})
        # show_started_at unchanged (delta = 0)
        assert s.show_started_at == pytest.approx(t0)

    def test_resume_no_anchors_set_no_crash(self, monkeypatch):
        # All anchor fields None — resume must not crash
        s = _fresh_state_with_pace_table()
        monkeypatch.setattr(server, "state", s)
        # Note: leave show_started_at, _projection_anchor_at,
        # last_match_ts at their default values (None / 0.0)
        t0 = 1000.0
        monkeypatch.setattr(server.time, "monotonic", lambda: t0)
        server.handle_operator_command({"action": "pause"})
        monkeypatch.setattr(server.time, "monotonic", lambda: t0 + 5)
        server.handle_operator_command({"action": "pause"})
        # No exception — that's the test.
        assert s.paused is False

    def test_paused_at_set_on_pause_only(self, monkeypatch):
        s = _fresh_state_with_pace_table()
        monkeypatch.setattr(server, "state", s)
        t0 = 1000.0
        monkeypatch.setattr(server.time, "monotonic", lambda: t0)
        # Initially: not paused, _paused_at None
        assert s.paused is False
        assert s._paused_at is None
        server.handle_operator_command({"action": "pause"})
        assert s.paused is True
        assert s._paused_at == t0
        server.handle_operator_command({"action": "pause"})
        assert s.paused is False
        assert s._paused_at is None


# ─── Test 2: GOTO re-anchors show clock ────────────────────────────


class TestGotoReanchorsShowClock:

    def test_goto_zero_resets_to_preshow_state(self, monkeypatch):
        # 2026-05-11 (Joris): GOTO 0 = pre-show state. The actor is
        # ABOUT to start (operator selected seg 0 for preview/display),
        # but hasn't spoken yet. show_started_at / show_start_seg /
        # projection anchors / last_match_ts all CLEARED. Clock starts
        # only when the first actual match anchors.
        # Previously this set show_started_at = NOW, which started the
        # timer immediately so the operator's GOTO tile showed
        # accumulating drift before the actor even spoke.
        s = _fresh_state_with_pace_table()
        monkeypatch.setattr(server, "state", s)
        # Mid-show: 12 minutes in
        t0 = 1000.0
        s.show_started_at = t0
        monkeypatch.setattr(server.time, "monotonic", lambda: t0 + 720)

        server.handle_operator_command({"action": "goto", "index": 0})
        # show_started_at cleared (pre-show — no clock running)
        assert s.show_started_at is None
        assert s.show_start_seg is None
        # projection anchors also cleared
        assert s._projection_anchor_at is None
        assert s._projection_anchor_seg is None
        # last_match_ts back to 0.0 (the pre-anchor sentinel)
        assert s.last_match_ts == 0.0

    def test_goto_n_anchors_clock_to_pace_table_value(self, monkeypatch):
        # GOTO N with pace_table loaded → clock = pace_table[N]
        pace_table = {0: 0.0, 50: 180.0, 100: 360.0, 150: 540.0}
        s = _fresh_state_with_pace_table(pace_table)
        monkeypatch.setattr(server, "state", s)
        t0 = 1000.0
        # We're 800s into a show that drifted; we GOTO seg 50 to realign
        s.show_started_at = t0
        monkeypatch.setattr(server.time, "monotonic", lambda: t0 + 800)

        server.handle_operator_command({"action": "goto", "index": 50})
        # Expected: show_started_at = (t0 + 800) - 180 = t0 + 620
        # → clock at this moment = (t0+800) - (t0+620) = 180s = pace_table[50]
        assert s.show_started_at == pytest.approx(t0 + 800 - 180)
        elapsed = (t0 + 800) - s.show_started_at
        assert elapsed == pytest.approx(180.0)

    def test_goto_n_uses_closest_pace_table_entry(self, monkeypatch):
        # Sparse pace_table: GOTO to a seg not in the table → use closest
        pace_table = {0: 0.0, 50: 180.0, 100: 360.0}
        s = _fresh_state_with_pace_table(pace_table)
        monkeypatch.setattr(server, "state", s)
        t0 = 1000.0
        monkeypatch.setattr(server.time, "monotonic", lambda: t0 + 1000)

        # GOTO 47 — closest is 50, so clock should anchor to 180s
        server.handle_operator_command({"action": "goto", "index": 47})
        elapsed = (t0 + 1000) - s.show_started_at
        assert elapsed == pytest.approx(180.0)

    def test_goto_n_no_pace_table_leaves_show_started_unchanged(self, monkeypatch):
        # No pace_table → don't change show_started_at (no way to know
        # the right offset). GOTO 0 still resets (special case).
        s = _fresh_state_with_pace_table()  # no pace_table
        monkeypatch.setattr(server, "state", s)
        t0 = 1000.0
        s.show_started_at = t0
        monkeypatch.setattr(server.time, "monotonic", lambda: t0 + 600)

        server.handle_operator_command({"action": "goto", "index": 50})
        # show_started_at unchanged — fall back gracefully
        assert s.show_started_at == pytest.approx(t0)

    def test_goto_n_still_anchors_projection(self, monkeypatch):
        # Even when re-anchoring show_started_at, the projection anchor
        # also gets set (existing _reanchor_on_match behavior).
        pace_table = {0: 0.0, 50: 180.0}
        s = _fresh_state_with_pace_table(pace_table)
        monkeypatch.setattr(server, "state", s)
        t0 = 1000.0
        monkeypatch.setattr(server.time, "monotonic", lambda: t0 + 800)

        server.handle_operator_command({"action": "goto", "index": 50})
        # Both anchors should be set
        assert s._projection_anchor_at == pytest.approx(t0 + 800)
        assert s._projection_anchor_seg == 50


# ─── Test 3: Voice match (Tier 1/2/3) re-anchors EVERYTHING ────────
#
# Joris's spec (2026-05-06 morning): every voice match must re-anchor
# both the projection AND the show clock — same as manual GOTO. This
# way, when Tier 3 emergency rescue fires after 25+ misses, its search
# window expands forward+backward from "where the actor last spoke"
# rather than "where we anchored at show start".


class TestVoiceMatchReanchorsClock:
    """Voice match (any tier) calls _reanchor_on_match → both projection
    AND show_started_at update."""

    def test_voice_match_at_seg_30_anchors_clock_to_5min(self):
        # The example from Joris: voice match at seg 30, pace_table says
        # seg 30 = 5 minutes, cockpit should snap clock to 5:00.
        s = _fresh_state_with_pace_table({0: 0.0, 30: 300.0, 60: 600.0})
        # Mid-show drift: we've been running 600s real-time but the matcher
        # finally locks in at seg 30 (which "should be" 5min in)
        match_ts = 1000.0 + 600.0
        server._reanchor_on_match(s, ts=match_ts, seg_idx=30)

        # Projection anchored
        assert s._projection_anchor_at == pytest.approx(match_ts)
        assert s._projection_anchor_seg == 30
        # Show clock re-anchored: clock at this moment = 300s (5 min)
        assert s.show_started_at == pytest.approx(match_ts - 300.0)
        clock_now = match_ts - s.show_started_at
        assert clock_now == pytest.approx(300.0), (
            "Voice match at seg 30 should anchor the cockpit clock to "
            "pace_table[30] = 300s (5 minutes), per Joris spec."
        )

    def test_voice_match_at_seg_0_resets_clock(self):
        # First match of show at seg 0 → clock = 0:00
        s = _fresh_state_with_pace_table({0: 0.0, 50: 180.0})
        ts = 1000.0
        server._reanchor_on_match(s, ts=ts, seg_idx=0)
        assert s.show_started_at == pytest.approx(ts)
        # Clock at this moment = 0
        assert (ts - s.show_started_at) == pytest.approx(0.0)

    def test_voice_match_no_pace_table_leaves_clock_alone(self):
        # No pace_table → projection anchors but show clock unchanged
        s = _fresh_state_with_pace_table()  # no pace_table
        s.show_started_at = 500.0
        ts = 1000.0
        server._reanchor_on_match(s, ts=ts, seg_idx=42)
        # Projection anchored
        assert s._projection_anchor_at == pytest.approx(ts)
        assert s._projection_anchor_seg == 42
        # Show clock unchanged (no way to compute the right offset)
        assert s.show_started_at == pytest.approx(500.0)

    def test_voice_match_uses_closest_seg_in_sparse_table(self):
        # pace_table has 0/50/100; voice match lands on seg 47 → use 50's value
        s = _fresh_state_with_pace_table({0: 0.0, 50: 180.0, 100: 360.0})
        ts = 1000.0
        server._reanchor_on_match(s, ts=ts, seg_idx=47)
        # Should anchor as if seg 50: clock = 180s
        assert s.show_started_at == pytest.approx(ts - 180.0)

    def test_voice_match_then_tier3_uses_match_anchor_for_search_window(self):
        """End-to-end: voice match at seg 30 → 25+ misses → Tier 3 fires →
        its expected_seg should be computed from the match anchor (seg 30
        + elapsed since match), NOT from a stale show_started_at.

        This is the failure mode Joris cares about: if voice match
        doesn't re-anchor the clock, Tier 3 rescue would try to find the
        actor 30 minutes into the show even though the matcher just saw
        them at seg 30 a few seconds ago.
        """
        s = _fresh_state_with_pace_table({0: 0.0, 30: 300.0, 60: 600.0})
        # Stale anchor: show_started_at was set at t=500, suggesting we're
        # currently 30 minutes into the show — but actually the actor is
        # only at seg 30 (5 min worth of script).
        s.show_started_at = 500.0  # stale — pretends 30 min elapsed if now=2300

        # Voice match at seg 30 at t=2000 (so after re-anchor, clock = 300s)
        match_ts = 2000.0
        server._reanchor_on_match(s, ts=match_ts, seg_idx=30)

        # show_started_at should now be 2000 - 300 = 1700, not stale 500
        assert s.show_started_at == pytest.approx(1700.0)

        # Now simulate "25+ misses" — Tier 3 would compute expected_seg
        # using the empirical projection. Use the public helper
        # _empirical_expected_with_anchor to verify the result.
        # 5 seconds after match, expected_seg should still be near 30,
        # NOT 60 (which would be the case if we used the stale anchor).
        later_ts = match_ts + 5.0
        expected = server._empirical_expected_with_anchor(s, later_ts)
        # pace_table is {0: 0, 30: 300, 60: 600} — 5s after seg-30 anchor,
        # target_elapsed = 300 + 5 = 305s. Closest seg with that elapsed is
        # still 30 (at 300s) — 60 is at 600s, much further.
        assert expected == 30 or expected == 31, (
            f"Tier 3 expected_seg should hover near 30 just after "
            f"voice match at 30; got {expected}."
        )
