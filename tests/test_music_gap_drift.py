"""Silence-freeze drift defense (2026-05-10, Joris).

Bug history:
  Joris reported the operator's "expected position" cursor drifts forward
  during musical interludes when the actor isn't speaking. Pace projection
  is purely linear (anchor_seg + elapsed × pace), so wall-clock advances
  the cursor through silence.

First fix attempt (`_clamp_live_to_empirical`): take min(live, empirical)
  to use the pace_table's encoded music gaps. Useful in theory, but
  pace_table averages past shows and is wrong for any specific run
  (seg 3 → seg 4 was 5s in some shows, 32s in others — averaged to 10s).
  So both projections agreed (incorrectly) that the cursor should advance
  during this show's actual 26s music between those segs.

Final fix (`_clamp_during_silence`): freeze the cursor at the last match
  anchor when state._last_speech_ts shows no speech has been heard for
  SILENCE_FREEZE_GRACE_S. The streaming pipeline updates _last_speech_ts
  on every audio block where energy > threshold; the clamp reads it.
  Cursor advances only while actor is actively speaking.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import server  # noqa: E402


def _state_with_anchor_and_pace(anchor_seg: int, anchor_at: float,
                                  pace_segs_per_s: float,
                                  pace_table: dict = None,
                                  n_segments: int = 628):
    """Build an AppState with:
    - Projection anchor at (anchor_seg, anchor_at)
    - 5+ pace_history entries supporting `pace_segs_per_s` (so live-pace
      confidence is high → live wins over empirical without our clamp)
    - Optional pace_table (only relevant for empirical fallback path)
    - Enough segments that clamping doesn't hit array bounds
    """
    s = server.AppState()
    s.segments = [server.Segment(id=str(i), fr=f"fr{i}", en=f"en{i}")
                   for i in range(n_segments)]
    s.show_started_at = anchor_at - 100.0
    s.show_start_seg = max(0, anchor_seg - int(pace_segs_per_s * 100))
    s._projection_anchor_at = anchor_at
    s._projection_anchor_seg = anchor_seg
    s._pace_history = []
    for i in range(5):
        ts = anchor_at - (4 - i) * 5.0
        seg = anchor_seg - int((4 - i) * 5.0 * pace_segs_per_s)
        s._pace_history.append((ts, max(0, seg)))
    if pace_table is not None:
        s._pace_table = pace_table
    return s


class TestSilenceFreezeDrift:
    """Regression tests for the 2026-05-10 silence-freeze drift fix."""

    def test_clamp_returns_live_when_no_anchor(self):
        """Pre-first-match: no anchor exists, can't freeze. Pass through."""
        s = server.AppState()
        # No projection anchor set (anchor_seg is None)
        assert s._projection_anchor_seg is None
        clamped = server._clamp_during_silence(s, now=100.0, live_seg_raw=42.5)
        assert clamped == 42.5

    def test_clamp_returns_live_when_no_speech_ever_heard(self):
        """If _last_speech_ts is 0.0 (never updated), don't freeze.
        Default state — let live drive. Avoids freezing on cold start."""
        s = _state_with_anchor_and_pace(
            anchor_seg=10, anchor_at=100.0, pace_segs_per_s=0.25,
        )
        s._last_speech_ts = 0.0  # default, no speech yet
        clamped = server._clamp_during_silence(s, now=200.0, live_seg_raw=125.0)
        assert clamped == 125.0

    def test_clamp_returns_live_during_active_speech(self):
        """Actor is currently speaking (recent _last_speech_ts) — clamp
        should pass live through. Cursor advances on real progression."""
        s = _state_with_anchor_and_pace(
            anchor_seg=10, anchor_at=100.0, pace_segs_per_s=0.25,
        )
        # Speech detected 0.3s ago — still inside the grace window
        s._last_speech_ts = 100.0 - 0.3
        clamped = server._clamp_during_silence(s, now=100.0, live_seg_raw=15.0)
        assert clamped == 15.0

    def test_clamp_returns_live_inside_grace_window(self):
        """Just after last speech (within SILENCE_FREEZE_GRACE_S) — still
        treated as active speech. Avoids freezing on natural <1.5s gaps
        between phrases."""
        s = _state_with_anchor_and_pace(
            anchor_seg=10, anchor_at=100.0, pace_segs_per_s=0.25,
        )
        # 1.0s after last speech — inside default 1.5s grace
        s._last_speech_ts = 100.0
        clamped = server._clamp_during_silence(s, now=101.0, live_seg_raw=15.0)
        assert clamped == 15.0

    def test_clamp_freezes_at_anchor_during_silence(self):
        """THE BUG: actor stops speaking, music plays. Live-pace would
        advance the cursor; clamp freezes it at last anchor seg."""
        s = _state_with_anchor_and_pace(
            anchor_seg=3, anchor_at=100.0, pace_segs_per_s=0.25,
        )
        # 5s past last speech — well outside grace window
        s._last_speech_ts = 100.0
        # Live would say seg 3 + 26s × 0.25 = 9.5
        live_raw = 3 + 26.0 * 0.25
        clamped = server._clamp_during_silence(s, now=126.0, live_seg_raw=live_raw)
        assert clamped == 3.0, (
            f"clamp should freeze at anchor seg=3 during silence, got {clamped}"
        )

    def test_clamp_freezes_throughout_long_music(self):
        """Even after very long silence (full music number, scene change),
        cursor stays frozen at anchor — until speech resumes."""
        s = _state_with_anchor_and_pace(
            anchor_seg=337, anchor_at=1000.0, pace_segs_per_s=0.25,
        )
        s._last_speech_ts = 1000.0  # last speech at anchor time
        # 200s of music (longest production gap)
        for dt in (5, 30, 60, 100, 150, 200):
            live_raw = 337 + dt * 0.25
            clamped = server._clamp_during_silence(
                s, now=1000.0 + dt, live_seg_raw=live_raw
            )
            assert clamped == 337.0, (
                f"drift at dt={dt}s: live={live_raw}, clamped={clamped}"
            )

    def test_clamp_releases_when_speech_resumes(self):
        """After music ends and actor resumes speaking, the clamp
        releases and live projection drives the cursor again."""
        s = _state_with_anchor_and_pace(
            anchor_seg=3, anchor_at=100.0, pace_segs_per_s=0.25,
        )
        # 30s of silence (music) — initial speech at t=100
        s._last_speech_ts = 100.0
        live_raw = 3 + 30 * 0.25  # 10.5
        clamped = server._clamp_during_silence(s, now=130.0, live_seg_raw=live_raw)
        assert clamped == 3.0  # frozen during music

        # Speech resumes — _last_speech_ts updates
        s._last_speech_ts = 130.5
        live_raw = 3 + 31 * 0.25  # 10.75
        clamped = server._clamp_during_silence(s, now=131.0, live_seg_raw=live_raw)
        # Within grace, live raw passes through
        assert clamped == 10.75

    def test_clamp_no_regression_during_normal_dialogue(self):
        """In normal dialogue (continuous speech), the clamp is a no-op.
        Regression guard against over-freezing."""
        s = _state_with_anchor_and_pace(
            anchor_seg=100, anchor_at=1000.0, pace_segs_per_s=0.2,
        )
        # Continuous speech: _last_speech_ts is always recent
        for dt in (1, 5, 10, 25, 60):
            s._last_speech_ts = 1000.0 + dt - 0.2  # 200ms ago
            live_raw = 100 + dt * 0.2
            clamped = server._clamp_during_silence(
                s, now=1000.0 + dt, live_seg_raw=live_raw
            )
            assert clamped == live_raw, (
                f"clamp regressed at dt={dt}s: live={live_raw}, clamped={clamped}"
            )

    def test_clamp_does_not_pull_backward(self):
        """If live happens to be smaller than anchor (rare — e.g. just
        after a re-anchor with a slightly negative pace estimate), the
        clamp passes live through (uses min). Don't push the cursor
        forward to anchor when live is already behind."""
        s = _state_with_anchor_and_pace(
            anchor_seg=10, anchor_at=100.0, pace_segs_per_s=0.25,
        )
        s._last_speech_ts = 100.0
        # Live raw = 9 (somehow behind the anchor — defensive case)
        live_raw = 9.0
        clamped = server._clamp_during_silence(s, now=110.0, live_seg_raw=live_raw)
        # Should remain 9 (don't push forward to anchor=10)
        assert clamped == 9.0

    def test_broadcast_helper_freezes_during_silence(self):
        """Integration: _compute_expected_for_broadcast freezes when
        live-pace path wins but actor is silent. Reproduce Joris's
        report end-to-end."""
        s = _state_with_anchor_and_pace(
            anchor_seg=3, anchor_at=100.0, pace_segs_per_s=0.25,
        )
        # 20s of silence after seg 3 match
        s._last_speech_ts = 100.0
        result = server._compute_expected_for_broadcast(s, now=120.0)
        assert result is not None
        assert result["pace_source"] == "live"
        assert result["expected_seg"] == 3, (
            f"broadcast helper should freeze at anchor during silence: "
            f"got {result['expected_seg']}, expected 3"
        )

    def test_broadcast_helper_freezes_during_silence_empirical_path(self):
        """The empirical fallback path must also clamp during silence.

        After ~38s without a match, live-pace confidence decays below
        EMERGENCY_MIN_CONF and the broadcast helper falls back to
        empirical (uses pace_table timing). Without the clamp on this
        branch, expected_seg drifts forward through music/silence even
        though the actor isn't speaking — Joris reproduced this on
        2026-05-10 with pace_source='empirical' and expected_seg far
        ahead of current_seg.
        """
        # Build a state with a pace_table — empirical path needs it.
        # Use a dense pace_table around seg 60 so empirical advances if
        # not clamped.
        pace_table = {i: float(i * 5) for i in range(0, 200)}
        s = _state_with_anchor_and_pace(
            anchor_seg=60, anchor_at=1000.0, pace_segs_per_s=0.2,
            pace_table=pace_table,
        )
        # 60s past last match — well outside live-pace's confidence window
        # (decays to floor by 60s) AND outside the silence-freeze grace.
        # Anchor speech 60s ago.
        s._last_speech_ts = 1000.0
        # Last match was at t=1000 too — so live-pace is stale.
        result = server._compute_expected_for_broadcast(s, now=1060.0)
        assert result is not None
        # Should be empirical (live decayed to <0.4 confidence)
        assert result["pace_source"] == "empirical", (
            f"expected empirical fallback, got {result['pace_source']}"
        )
        # And the clamp must hold the cursor at the anchor seg
        assert result["expected_seg"] == 60, (
            f"empirical path drifted: expected 60, got {result['expected_seg']}"
        )

    def test_broadcast_helper_advances_during_dialogue(self):
        """In normal dialogue, broadcast helper returns the live
        projection unchanged. Guards against over-freezing."""
        s = _state_with_anchor_and_pace(
            anchor_seg=100, anchor_at=1000.0, pace_segs_per_s=0.2,
        )
        # Continuous speech
        s._last_speech_ts = 1024.5  # 0.5s before now
        result = server._compute_expected_for_broadcast(s, now=1025.0)
        assert result is not None
        assert result["pace_source"] == "live"
        # Live: 100 + 25×0.2 = 105
        assert result["expected_seg"] == 105

    def test_clamp_is_pure_no_state_mutation(self):
        """Helper must not mutate state — called from broadcast hot path."""
        s = _state_with_anchor_and_pace(
            anchor_seg=3, anchor_at=100.0, pace_segs_per_s=0.25,
        )
        s._last_speech_ts = 100.0
        before = {
            "anchor_at": s._projection_anchor_at,
            "anchor_seg": s._projection_anchor_seg,
            "last_speech_ts": s._last_speech_ts,
            "pace_history_len": len(s._pace_history),
        }
        for dt in (5, 20, 60):
            live_raw = 3 + dt * 0.25
            server._clamp_during_silence(s, now=100.0 + dt, live_seg_raw=live_raw)
        after = {
            "anchor_at": s._projection_anchor_at,
            "anchor_seg": s._projection_anchor_seg,
            "last_speech_ts": s._last_speech_ts,
            "pace_history_len": len(s._pace_history),
        }
        assert before == after, "clamp helper mutated state"


class TestStateLastSpeechTsField:
    """Regression: state._last_speech_ts must exist with default 0.0."""

    def test_default_value(self):
        s = server.AppState()
        assert hasattr(s, "_last_speech_ts")
        assert s._last_speech_ts == 0.0

    def test_field_is_float(self):
        s = server.AppState()
        s._last_speech_ts = 123.456
        assert isinstance(s._last_speech_ts, float)
