"""Step 4 tests — live pace estimator.

What Step 4 does:
- Adds `_compute_live_pace(state, now)` pure helper that returns
  `(pace_segs_per_sec: float, confidence: float in [0, 1])` OR `None` if
  the pace cannot be grounded yet.
- Uses the last LIVE_PACE_WINDOW_N entries of `_pace_history` to estimate
  the actor's current rate of progress through the script.
- Confidence reflects: number of entries used, recency of last match
  (staleness penalty), and seg-progression direction (monotonic = high).

Why a pure function: Step 5 (emergency rescue) will call this on every
no-match cascade tick to decide whether to trust the rate estimate
enough to extrapolate "where should the actor be now?". Pure = trivially
testable + no race conditions.

What MUST NOT change:
- _pace_history, show_started_at, show_start_seg (read-only access)
- find_match(), broadcast_subtitle, the matching pipeline
- Step 3 helpers (_maybe_mark_show_started, _record_match_for_pace)
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import server  # noqa: E402


def _fresh_state():
    """Return a fresh AppState for each test."""
    return server.AppState()


# ─── 1. Cannot-estimate cases — returns None ─────────────────────────────

class TestReturnsNone:

    def test_empty_history(self):
        s = _fresh_state()
        assert s._pace_history == []
        result = server._compute_live_pace(s, now=100.0)
        assert result is None

    def test_single_entry(self):
        # One match alone — can't compute a rate from a single point.
        s = _fresh_state()
        s._pace_history = [(100.0, 0)]
        result = server._compute_live_pace(s, now=110.0)
        assert result is None

    def test_zero_time_span(self):
        # All entries at same ts — degenerate, can't divide by zero.
        # Defensive case (shouldn't happen in practice given monotonic clock).
        s = _fresh_state()
        s._pace_history = [(100.0, 0), (100.0, 1), (100.0, 2)]
        result = server._compute_live_pace(s, now=100.0)
        assert result is None


# ─── 2. Healthy estimation cases ─────────────────────────────────────────

class TestHealthyEstimation:

    def test_steady_pace_returns_correct_rate(self):
        # 5 matches, 1 seg per 10 seconds = 0.1 segs/sec
        s = _fresh_state()
        s._pace_history = [(100.0, 0), (110.0, 1), (120.0, 2),
                           (130.0, 3), (140.0, 4)]
        result = server._compute_live_pace(s, now=140.0)
        assert result is not None
        pace, confidence = result
        assert pace == pytest.approx(0.1, abs=1e-6)
        assert confidence > 0.5  # healthy data, recent → high confidence

    def test_fast_pace(self):
        # 5 segs in 10 seconds = 0.5 segs/sec (fast monologue)
        s = _fresh_state()
        s._pace_history = [(100.0, 0), (102.5, 1), (105.0, 2),
                           (107.5, 3), (110.0, 4)]
        result = server._compute_live_pace(s, now=110.0)
        pace, confidence = result
        assert pace == pytest.approx(0.4, abs=1e-6)  # 4 segs / 10s
        assert confidence > 0.5

    def test_slow_pace(self):
        # 4 segs in 200 seconds = 0.02 segs/sec (slow theatrical scene)
        s = _fresh_state()
        s._pace_history = [(100.0, 0), (150.0, 1), (200.0, 2),
                           (250.0, 3), (300.0, 4)]
        result = server._compute_live_pace(s, now=300.0)
        pace, confidence = result
        assert pace == pytest.approx(0.02, abs=1e-6)  # 4 segs / 200s
        assert confidence > 0.4


# ─── 3. Window logic — only last LIVE_PACE_WINDOW_N entries used ─────────

class TestWindow:

    def test_uses_only_last_window(self):
        # Older entries at slow pace, newer entries at fast pace.
        # Estimate must reflect the FAST pace (recent), not blend with slow.
        s = _fresh_state()
        N = server.LIVE_PACE_WINDOW_N
        # Slow tail: 1 seg per 100s (way before window)
        slow = [(float(i * 100), i) for i in range(20)]
        # Fast head: 1 seg per 1s, picking up at seg 100
        fast_start_ts = slow[-1][0] + 1000  # large time gap
        fast = [(fast_start_ts + i, 100 + i) for i in range(N)]
        s._pace_history = slow + fast
        # Cap kicks in if PACE_HISTORY_MAX_ENTRIES < len(slow)+len(fast),
        # but we're testing the window logic independently of cap.
        result = server._compute_live_pace(s, now=fast[-1][0])
        pace, _ = result
        # Should reflect the fast region (~1.0 segs/sec) not the slow blend
        assert pace > 0.5

    def test_works_when_history_smaller_than_window(self):
        # If we have only 3 entries and window is 10, use what we have.
        s = _fresh_state()
        s._pace_history = [(0.0, 0), (10.0, 1), (20.0, 2)]
        result = server._compute_live_pace(s, now=20.0)
        assert result is not None
        pace, confidence = result
        assert pace == pytest.approx(0.1, abs=1e-6)
        # Lower confidence than a full window
        assert confidence < 1.0


# ─── 4. Staleness penalty ────────────────────────────────────────────────

class TestStaleness:

    def test_recent_match_high_confidence(self):
        # Last match at now-2s — very fresh
        s = _fresh_state()
        s._pace_history = [(100.0, 0), (110.0, 1), (120.0, 2),
                           (130.0, 3), (140.0, 4)]
        result_fresh = server._compute_live_pace(s, now=142.0)
        _, conf_fresh = result_fresh
        assert conf_fresh > 0.6

    def test_stale_match_lower_confidence(self):
        # Same data, but `now` is far in the future — pace is stale
        s = _fresh_state()
        s._pace_history = [(100.0, 0), (110.0, 1), (120.0, 2),
                           (130.0, 3), (140.0, 4)]
        result_stale = server._compute_live_pace(s, now=200.0)  # 60s after last
        _, conf_stale = result_stale
        # Compare with fresh
        result_fresh = server._compute_live_pace(s, now=142.0)
        _, conf_fresh = result_fresh
        assert conf_stale < conf_fresh

    def test_very_stale_match_minimum_confidence(self):
        s = _fresh_state()
        s._pace_history = [(100.0, 0), (110.0, 1), (120.0, 2),
                           (130.0, 3), (140.0, 4)]
        # 5 minutes after last match — very stale; pace estimate is suspect
        result = server._compute_live_pace(s, now=440.0)
        pace, conf = result
        # Pace number itself is still computed (Step 5 may still want it)
        # but confidence floor reflects deep staleness
        assert conf < 0.3


# ─── 5. Defensive — degenerate progressions ──────────────────────────────

class TestDefensive:

    def test_zero_seg_progress_low_confidence(self):
        # All entries at same seg_idx (matcher pinned). Pace = 0,
        # confidence should be near floor — Step 5 must NOT trust this.
        s = _fresh_state()
        s._pace_history = [(100.0, 5), (110.0, 5), (120.0, 5),
                           (130.0, 5), (140.0, 5)]
        result = server._compute_live_pace(s, now=140.0)
        assert result is not None
        pace, conf = result
        assert pace == 0.0
        assert conf < 0.3

    def test_backward_progression_returns_zero_pace_low_confidence(self):
        # _record_match_for_pace only feeds Tier 1 monotonic matches,
        # so this shouldn't happen in practice. But defensive: if the
        # window's last seg < first seg (e.g. due to a future bug or
        # manual injection), pace is non-positive — never extrapolate.
        s = _fresh_state()
        s._pace_history = [(100.0, 10), (110.0, 9), (120.0, 8),
                           (130.0, 7), (140.0, 6)]
        result = server._compute_live_pace(s, now=140.0)
        # Either None or near-zero pace with low confidence — both acceptable
        if result is not None:
            pace, conf = result
            assert pace <= 0.0
            assert conf < 0.3


# ─── 6. Constants are sane ───────────────────────────────────────────────

class TestConstants:

    def test_window_n_is_reasonable(self):
        # Should be small enough to adapt to pace changes (e.g. fast act 2),
        # large enough to be stable (3+ entries minimum).
        assert 5 <= server.LIVE_PACE_WINDOW_N <= 20

    def test_staleness_threshold_is_reasonable(self):
        # The "fully stale" threshold should be in the 30s-300s range —
        # a typical theatrical pause is < 30s; a real desync is > 60s.
        assert 30.0 <= server.LIVE_PACE_STALENESS_FULL_S <= 300.0


# ─── 7. Purity — no state mutation ───────────────────────────────────────

class TestPurity:

    def test_does_not_mutate_pace_history(self):
        s = _fresh_state()
        original = [(100.0, 0), (110.0, 1), (120.0, 2),
                    (130.0, 3), (140.0, 4)]
        s._pace_history = list(original)
        server._compute_live_pace(s, now=145.0)
        assert s._pace_history == original

    def test_does_not_mutate_show_started_at(self):
        s = _fresh_state()
        s.show_started_at = 100.0
        s.show_start_seg = 0
        s._pace_history = [(100.0, 0), (110.0, 1), (120.0, 2),
                           (130.0, 3), (140.0, 4)]
        server._compute_live_pace(s, now=145.0)
        assert s.show_started_at == 100.0
        assert s.show_start_seg == 0
