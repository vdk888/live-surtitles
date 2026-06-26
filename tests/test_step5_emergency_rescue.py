"""Step 5 tests — emergency rescue (Tier 3).

What Step 5 does:
- Adds `tier2_match_in_range(transcription, start_idx, end_idx, ...)` in
  embeddings.py — pure semantic scan over an arbitrary absolute range,
  with no skip cap (the explicit range IS the bound).
- Adds `try_emergency_rescue(state, transcription, now)` in server.py —
  orchestration helper that gates on (anchor exists, cooldown, deep
  cascade, pace confidence), then computes expected_seg and asks
  tier2_match_in_range to scan a window around it.
- Adds `_last_emergency_rescue_at: Optional[float]` field to AppState
  (cooldown bookkeeping) and `_emergency_rescue_count` increment.
- Wires `try_emergency_rescue` AFTER the Tier 2 attempt fails, BEFORE
  the no_match_count increment. On a hit: marks intermediate segs
  spoken, advances current_pos, resets cascade, broadcasts mode='B3'.

Why these are testable without real embeddings:
- `tier2_match_in_range` requires a loaded ONNX session, so we monkeypatch
  the module-level `_session` and `_segment_embeddings` with deterministic
  arrays.
- `try_emergency_rescue` is gated entirely on state + a swappable
  rescue-scan callable, so we don't need real embeddings at all — we
  monkeypatch the inner call.

What MUST NOT change:
- find_match() (Tier 1) untouched
- tier2_match() (Tier 2) untouched
- broadcast_subtitle() ordering preserved
- Manual goto handler unchanged from Step 3
- AppState fields from Steps 2 + 3 + 4 unchanged
"""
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
    """Return a fresh AppState for each test."""
    return server.AppState()


# ─── 1. AppState has the cooldown field ──────────────────────────────────

class TestAppStateField:

    def test_last_emergency_rescue_at_default_none(self):
        s = _fresh_state()
        assert hasattr(s, "_last_emergency_rescue_at")
        assert s._last_emergency_rescue_at is None

    def test_emergency_rescue_count_unchanged_from_step2(self):
        s = _fresh_state()
        assert s._emergency_rescue_count == 0


# ─── 2. tier2_match_in_range — pure semantic scan with explicit bounds ──

class TestTier2MatchInRange:
    """We monkeypatch the embeddings module's globals so we don't need a
    real ONNX session for these tests."""

    @pytest.fixture(autouse=True)
    def reset_embeddings(self, monkeypatch):
        # Save and restore module-level state. Each test sets up its own.
        original_session = emb_tier2._session
        original_segment_embeddings = emb_tier2._segment_embeddings
        yield
        emb_tier2._session = original_session
        emb_tier2._segment_embeddings = original_segment_embeddings

    def _setup_embeddings(self, monkeypatch, segment_vectors, query_vector):
        """Helper: monkeypatch _session (truthy mock), embeddings array, and
        embed_text() to return the chosen query vector."""
        monkeypatch.setattr(emb_tier2, "_session", MagicMock())
        monkeypatch.setattr(
            emb_tier2,
            "_segment_embeddings",
            np.array(segment_vectors, dtype=np.float32),
        )
        monkeypatch.setattr(
            emb_tier2,
            "embed_text",
            lambda txt: np.array(query_vector, dtype=np.float32),
        )

    def test_returns_none_when_session_unavailable(self, monkeypatch):
        # Embeddings model not loaded → can't rescue
        monkeypatch.setattr(emb_tier2, "_session", None)
        monkeypatch.setattr(emb_tier2, "_segment_embeddings", None)
        result = emb_tier2.tier2_match_in_range(
            "some text", start_idx=0, end_idx=10, threshold=0.5,
        )
        assert result is None

    def test_returns_none_for_empty_transcription(self, monkeypatch):
        self._setup_embeddings(monkeypatch,
            segment_vectors=[[1.0, 0.0]] * 5,
            query_vector=[1.0, 0.0])
        result = emb_tier2.tier2_match_in_range(
            "", start_idx=0, end_idx=5, threshold=0.5,
        )
        assert result is None

    def test_returns_none_for_invalid_range(self, monkeypatch):
        self._setup_embeddings(monkeypatch,
            segment_vectors=[[1.0, 0.0]] * 5,
            query_vector=[1.0, 0.0])
        # start >= end
        result = emb_tier2.tier2_match_in_range(
            "abc def ghi jkl mno", start_idx=3, end_idx=3, threshold=0.5,
        )
        assert result is None

    def test_finds_best_match_in_range(self, monkeypatch):
        # 10 unit-length segs; only seg 5 aligns with the query.
        segs = [[1.0, 0.0]] * 10
        segs[5] = [0.0, 1.0]
        self._setup_embeddings(monkeypatch,
            segment_vectors=segs,
            query_vector=[0.0, 1.0])  # cosine 1.0 with seg 5, 0.0 with others
        result = emb_tier2.tier2_match_in_range(
            "abc def ghi jkl mno",
            start_idx=0, end_idx=10, threshold=0.5,
        )
        assert result is not None
        idx, sim = result
        assert idx == 5
        assert sim == pytest.approx(1.0, abs=1e-5)

    def test_respects_explicit_range(self, monkeypatch):
        # Best match (seg 5) is OUTSIDE the requested range.
        segs = [[1.0, 0.0]] * 10
        segs[5] = [0.0, 1.0]  # would be perfect match
        segs[2] = [0.5, 0.5]  # in-range partial match
        self._setup_embeddings(monkeypatch,
            segment_vectors=segs,
            query_vector=[0.0, 1.0])
        # Range excludes seg 5
        result = emb_tier2.tier2_match_in_range(
            "abc def ghi jkl mno",
            start_idx=0, end_idx=4, threshold=0.4,
        )
        # Should pick seg 2 (the in-range partial), not seg 5
        if result is not None:
            idx, _ = result
            assert idx == 2

    def test_excludes_already_spoken(self, monkeypatch):
        # Two equally-perfect matches; one is already spoken.
        segs = [[1.0, 0.0]] * 10
        segs[3] = [0.0, 1.0]
        segs[7] = [0.0, 1.0]
        self._setup_embeddings(monkeypatch,
            segment_vectors=segs,
            query_vector=[0.0, 1.0])
        result = emb_tier2.tier2_match_in_range(
            "abc def ghi jkl mno",
            start_idx=0, end_idx=10, threshold=0.5,
            already_spoken={3},
        )
        assert result is not None
        idx, _ = result
        assert idx == 7  # the unspoken match

    def test_no_skip_cap_unlike_tier2_match(self, monkeypatch):
        # tier2_match has TIER2_MAX_SKIP=6; tier2_match_in_range has none.
        # If we point tier2_match_in_range at a far range, it should match.
        segs = [[1.0, 0.0]] * 100
        segs[80] = [0.0, 1.0]
        self._setup_embeddings(monkeypatch,
            segment_vectors=segs,
            query_vector=[0.0, 1.0])
        result = emb_tier2.tier2_match_in_range(
            "abc def ghi jkl mno",
            start_idx=70, end_idx=90, threshold=0.5,
        )
        # No skip cap — should match seg 80 even though it's far from any
        # notional "current_pos"
        assert result is not None
        idx, _ = result
        assert idx == 80

    def test_below_threshold_returns_none(self, monkeypatch):
        # All matches score 0.3, threshold = 0.5
        segs = [[0.5, 0.5]] * 10
        self._setup_embeddings(monkeypatch,
            segment_vectors=segs,
            query_vector=[0.5, 0.5])  # cosine 0.5 (matches threshold exactly)
        # Set threshold to 0.51 so the 0.5 result fails
        result = emb_tier2.tier2_match_in_range(
            "abc def ghi jkl mno",
            start_idx=0, end_idx=10, threshold=0.51,
        )
        assert result is None


# ─── 3. try_emergency_rescue — orchestration ─────────────────────────────

class TestTryEmergencyRescue:
    """Tests the orchestration: gating, pace lookup, cooldown, state
    mutation. We monkeypatch tier2_match_in_range so we don't need real
    embeddings."""

    def _setup_state_ready_for_rescue(self):
        """A state that satisfies all preconditions for rescue except
        the actual no_match_count threshold."""
        s = _fresh_state()
        # Anchor set
        s.show_started_at = 100.0
        s.show_start_seg = 0
        # Healthy pace history — recent, monotonic, full
        s._pace_history = [(100.0 + i * 5, i) for i in range(10)]
        # Some segments
        s.segments = [server.Segment(id=str(i), fr=f"seg {i}", en=f"en {i}")
                       for i in range(200)]
        return s

    def test_returns_none_when_anchor_unset(self, monkeypatch):
        # show_started_at is None → never rescue (no extrapolation possible)
        s = self._setup_state_ready_for_rescue()
        s.show_started_at = None
        s.no_match_count = 100  # very deep cascade
        result = server.try_emergency_rescue(s, "transcript", now=300.0)
        assert result is None
        assert s._emergency_rescue_count == 0

    def test_returns_none_when_cascade_below_threshold(self, monkeypatch):
        s = self._setup_state_ready_for_rescue()
        s.no_match_count = 5  # below EMERGENCY_THRESHOLD
        result = server.try_emergency_rescue(s, "transcript", now=200.0)
        assert result is None

    def test_returns_none_when_pace_confidence_too_low(self, monkeypatch):
        # Pace history is very stale → confidence below EMERGENCY_MIN_CONF
        s = self._setup_state_ready_for_rescue()
        s.no_match_count = server.EMERGENCY_THRESHOLD + 1
        # Last pace entry was at ts=145; query at ts=400 → 255s stale, low conf
        result = server.try_emergency_rescue(s, "transcript", now=400.0)
        assert result is None
        assert s._emergency_rescue_count == 0

    def test_respects_cooldown(self, monkeypatch):
        s = self._setup_state_ready_for_rescue()
        s.no_match_count = server.EMERGENCY_THRESHOLD + 1
        s._last_emergency_rescue_at = 145.0
        # Query within cooldown
        result = server.try_emergency_rescue(
            s, "transcript",
            now=145.0 + server.EMERGENCY_COOLDOWN_S - 1,
        )
        assert result is None

    def test_fires_when_all_gates_pass(self, monkeypatch):
        s = self._setup_state_ready_for_rescue()
        s.no_match_count = server.EMERGENCY_THRESHOLD + 1
        s.current_pos = 5  # matcher stuck at seg 5

        # Monkeypatch the rescue scan to return a successful match.
        # Pace = 1 seg / 5s = 0.2 segs/sec. now=147 → elapsed=47s →
        # expected_seg = 0 + 47 * 0.2 = 9.4 → ~seg 9.
        # Range = [9-30, 9+30] clamped to [0, 39]. We return idx=9.
        called_with = {}
        def fake_scan(transcription, start_idx, end_idx, threshold, already_spoken=None):
            called_with["start"] = start_idx
            called_with["end"] = end_idx
            called_with["threshold"] = threshold
            return (9, 0.7)
        monkeypatch.setattr(emb_tier2, "tier2_match_in_range", fake_scan)
        # Also need _session truthy so the helper isn't bypassed
        monkeypatch.setattr(emb_tier2, "_session", MagicMock())

        result = server.try_emergency_rescue(s, "transcript", now=147.0)
        assert result is not None
        idx, sim = result
        assert idx == 9
        assert sim == pytest.approx(0.7)
        # State mutations
        assert s._emergency_rescue_count == 1
        assert s._last_emergency_rescue_at == 147.0
        # Range was anchored around expected_seg ≈ 9
        # expected_seg = 0 + (147 - 100) * 0.2 = 9.4 → 9
        # Bounds are now ASYMMETRIC (2026-05-05 evening, Joris confirmed):
        # 25% backward / 75% forward, total = 2 × dynamic_halfwidth.
        # cascade=26 → halfwidth=31 → total=62 → back=15 (≈ 0.25*62),
        # forward=47 (62-15). So scan range = [9-15, 9+47+1] clamped.
        expected_back, expected_fwd = server.dynamic_tier3_bounds(s)
        assert called_with["start"] == max(0, 9 - expected_back)
        assert called_with["end"] == min(200, 9 + expected_fwd + 1)

    def test_returns_none_when_scan_finds_nothing(self, monkeypatch):
        s = self._setup_state_ready_for_rescue()
        s.no_match_count = server.EMERGENCY_THRESHOLD + 1
        # Scan returns no match
        monkeypatch.setattr(emb_tier2, "tier2_match_in_range",
            lambda *args, **kwargs: None)
        monkeypatch.setattr(emb_tier2, "_session", MagicMock())
        result = server.try_emergency_rescue(s, "transcript", now=147.0)
        assert result is None
        # Counter NOT incremented on miss
        assert s._emergency_rescue_count == 0
        # Cooldown NOT updated on miss (so we can retry on next cascade tick)
        assert s._last_emergency_rescue_at is None

    def test_clamps_expected_seg_to_segments_bounds(self, monkeypatch):
        s = self._setup_state_ready_for_rescue()
        s.no_match_count = server.EMERGENCY_THRESHOLD + 1
        s.show_started_at = 100.0
        s.show_start_seg = 0
        # Force a wildly fast pace via fake history
        s._pace_history = [(100.0 + i * 0.1, i * 50) for i in range(10)]
        # At now=110 (10s elapsed), pace = 50 segs / sec → expected_seg ≈ 500.
        # But len(segments) == 200 → must clamp.
        called_with = {}
        def fake_scan(transcription, start_idx, end_idx, threshold, already_spoken=None):
            called_with["start"] = start_idx
            called_with["end"] = end_idx
            return None
        monkeypatch.setattr(emb_tier2, "tier2_match_in_range", fake_scan)
        monkeypatch.setattr(emb_tier2, "_session", MagicMock())

        server.try_emergency_rescue(s, "transcript", now=110.0)
        # Range must be within segments bounds
        assert called_with["start"] >= 0
        assert called_with["end"] <= 200

    def test_returns_none_when_tier2_unavailable(self, monkeypatch):
        # Even if all gates pass, if Tier 2 module isn't loaded, can't scan
        s = self._setup_state_ready_for_rescue()
        s.no_match_count = server.EMERGENCY_THRESHOLD + 1
        monkeypatch.setattr(emb_tier2, "_session", None)
        result = server.try_emergency_rescue(s, "transcript", now=147.0)
        assert result is None


# ─── 4. Source-level wiring guards ───────────────────────────────────────

class TestSourceWiring:
    """Verify try_emergency_rescue is called AFTER the Tier 2 attempt
    fails, BEFORE the no_match_count increment."""

    @pytest.fixture
    def server_src(self):
        return (ROOT / "server.py").read_text(encoding="utf-8")

    def test_try_emergency_rescue_called_in_pipeline(self, server_src):
        # Must be called somewhere in the matching pipeline. Distinguish
        # the CALL from the DEFINITION (`def try_emergency_rescue(...)`).
        # Look for the call form: `try_emergency_rescue(state,` (the call
        # passes state as the first arg; the def takes state_obj).
        assert "try_emergency_rescue(state, " in server_src, (
            "Expected a call to try_emergency_rescue(state, ...) in the "
            "matching pipeline"
        )

    def test_call_site_is_after_tier2_block(self, server_src):
        # The call must be AFTER the `MATCH [B2-semantic]` log line
        # (i.e., reached only when Tier 2 didn't return early). Use the
        # CALL form (not the def) to avoid matching the definition above.
        b2_log_pos = server_src.find('MATCH [B2-semantic]')
        rescue_call_pos = server_src.find("try_emergency_rescue(state, ")
        assert b2_log_pos > 0
        assert rescue_call_pos > b2_log_pos, (
            "try_emergency_rescue must be called AFTER the Tier 2 success "
            "log line, otherwise it would race with the Tier 2 success path"
        )

    def test_call_site_is_before_no_match_increment(self, server_src):
        # Must be called BEFORE the `state.no_match_count += 1` line at the
        # cascade tail — otherwise the cascade counter would mis-count.
        rescue_pos = server_src.find("try_emergency_rescue(state, ")
        # Find the no_match_count += 1 that follows the rescue site
        tail_increment = server_src.find(
            "state.no_match_count += 1", rescue_pos,
        )
        assert tail_increment > rescue_pos


# ─── 5. Constants are sane ───────────────────────────────────────────────

class TestConstants:

    def test_emergency_threshold_is_set(self):
        # Should be deeper than Tier 2's TIER2_MIN_NO_MATCH_STREAK (3) —
        # rescue is the LAST resort. Reasonable range: 15-50.
        assert 10 <= server.EMERGENCY_THRESHOLD <= 50
        assert server.EMERGENCY_THRESHOLD > emb_tier2.TIER2_MIN_NO_MATCH_STREAK

    def test_emergency_min_conf_is_set(self):
        # Confidence threshold for trusting the live pace.
        # Should be > 0 (need some confidence) and < 1 (don't be impossible).
        assert 0.2 <= server.EMERGENCY_MIN_CONF <= 0.7

    def test_emergency_match_threshold_relaxed_vs_tier2(self):
        # Rescue threshold should be at most Tier 2's threshold, ideally
        # slightly relaxed since the search is wider and we're already
        # in deep cascade territory.
        assert server.EMERGENCY_MATCH_THRESHOLD <= emb_tier2.TIER2_THRESHOLD

    def test_emergency_cooldown_is_reasonable(self):
        # Avoid thrash: a few seconds at minimum, a few minutes at most.
        assert 5.0 <= server.EMERGENCY_COOLDOWN_S <= 120.0

    def test_emergency_range_halfwidth_is_reasonable(self):
        # Window around expected_seg. Should be small enough to be
        # specific (not just "scan the whole script") and large enough
        # to handle pace error. 20-60 segments is reasonable.
        assert 10 <= server.EMERGENCY_RANGE_HALFWIDTH <= 100

    def test_max_rescue_forward_jump_is_reasonable(self):
        # Defense-in-depth cap (added 2026-05-08). Must be wide enough that
        # legitimate Tier 3 leaps still work (so > EMERGENCY_RANGE_HALFWIDTH
        # for typical scenes), but tight enough to prevent the seg 248 → 475
        # incident we saw on 2026-05-07. 30-100 is the reasonable band.
        assert hasattr(server, "MAX_RESCUE_FORWARD_JUMP")
        assert 30 <= server.MAX_RESCUE_FORWARD_JUMP <= 100


# ─── 6. Regression — 2026-05-07 incident reconstruction ─────────────────

class TestIncident20260507_RunawayProjection:
    """Reproduces the 2026-05-07 19:28:11 incident.

    Scenario: matcher confirmed seg 247 at 19:27:43. 28 seconds later,
    cascade=25 triggers rescue. Live pace from the rolling window was
    0.4 segs/s (artificially distorted by an earlier +56-seg leap).

    OLD (broken) math:
        show_started_at re-anchored via pace_table[247]=1197s →
        show_started_at = ts(19:27:43) - 1197 = ~19:07:46
        elapsed_at_19:28:11 = 1225s
        expected_seg = 0 + 1225 * 0.4 = 485   ← THIS IS THE BUG

    NEW (fixed) math, anchored on _projection_anchor_seg=247:
        elapsed_since_anchor = 28s
        expected_seg = 247 + 28 * 0.4 = 258   ← reasonable
    """

    @staticmethod
    def _scenario_state():
        s = server.AppState()
        # Last successful match was seg 247 at t=1197 (using pace_table
        # as the time-anchor: pace_table[247]=1197s).
        # We use absolute monotonic-style timestamps with t=1197 ↔ 19:27:43.
        last_match_ts = 1197.0
        # Re-anchor: show_started_at = last_match_ts - pace_table[247] = 0
        # show_start_seg = 0 (this is what _reanchor_on_match does)
        s.show_started_at = 0.0
        s.show_start_seg = 0
        # Projection anchor on the actual last match (the FIX uses this)
        s._projection_anchor_at = last_match_ts
        s._projection_anchor_seg = 247
        # Build a pace history that reproduces the 0.4 segs/s rate the
        # 19:28:11 incident saw. Window of 10 entries spanning 177s with a
        # 70-seg progression (matches log: seg 177 → 247 across 19:24:46 →
        # 19:27:43).
        s._pace_history = [
            (1020.0, 177),  # 19:24:46
            (1042.0, 181),  # 19:25:08
            (1050.0, 183),
            (1051.0, 184),
            (1056.0, 185),
            (1060.0, 186),
            (1067.0, 187),
            (1079.0, 188),
            (1090.0, 191),  # 19:25:56
            (1197.0, 247),  # 19:27:43  — last match
        ]
        # Current_pos is 248 (cascade started right after seg 247 match)
        s.current_pos = 248
        # 628 segments — full script
        s.segments = [server.Segment(id=str(i), fr=f"seg {i}", en=f"en {i}")
                       for i in range(628)]
        # Cascade exactly at threshold — same as the incident
        s.no_match_count = server.EMERGENCY_THRESHOLD
        # No prior rescue
        s._last_emergency_rescue_at = None
        return s, last_match_ts

    def test_expected_seg_no_longer_runs_to_485(self, monkeypatch):
        """The headline regression: expected_seg must NOT be ~485 anymore."""
        s, last_match_ts = self._scenario_state()
        rescue_now = last_match_ts + 28.0  # 19:28:11

        captured = {}
        def fake_scan(transcription, start_idx, end_idx, threshold,
                      already_spoken=None):
            captured["start"] = start_idx
            captured["end"] = end_idx
            return None  # rescue fails to fire — we only care about WHERE
        monkeypatch.setattr(emb_tier2, "tier2_match_in_range", fake_scan)
        monkeypatch.setattr(emb_tier2, "_session", MagicMock())

        server.try_emergency_rescue(s, "transcript", now=rescue_now)

        # The scan range was anchored on expected_seg. With the fix,
        # expected_seg ≈ 247 + 28*0.4 = 258. Old broken value was ~485.
        # We assert the search RANGE (start..end) sits in the seg-258
        # neighborhood, not the seg-485 wasteland.
        assert "start" in captured, "fake scan was never called — gating bug"
        center = (captured["start"] + captured["end"]) // 2
        assert center < 350, (
            f"expected_seg projection still runs away: scan center={center}. "
            f"With the fix it should be near 258, far below 350. "
            f"The old broken projection landed at ~485."
        )
        # And of course it must not be in the actual incident's wasteland
        assert captured["start"] < 400, (
            f"scan window starts at {captured['start']} — too far ahead. "
            f"Anchoring on _projection_anchor_seg=247 should keep us close."
        )

    def test_expected_seg_anchored_on_last_match(self, monkeypatch):
        """Tighter assertion: expected_seg = anchor_seg + Δt × pace."""
        s, last_match_ts = self._scenario_state()
        rescue_now = last_match_ts + 28.0

        captured = {}
        def fake_scan(transcription, start_idx, end_idx, threshold,
                      already_spoken=None):
            captured["start"] = start_idx
            captured["end"] = end_idx
            return None
        monkeypatch.setattr(emb_tier2, "tier2_match_in_range", fake_scan)
        monkeypatch.setattr(emb_tier2, "_session", MagicMock())

        server.try_emergency_rescue(s, "transcript", now=rescue_now)

        # Compute what expected_seg SHOULD be, post-fix
        pace_result = server._compute_live_pace(s, rescue_now)
        assert pace_result is not None
        pace, conf = pace_result
        # elapsed_since_anchor = 28s, anchor_seg = 247
        expected = int(round(247 + 28.0 * pace))
        # The scan window is centered on expected_seg, with asymmetric bounds
        # (25% back / 75% forward of the dynamic halfwidth). We can recover
        # expected_seg from start = expected - backward, end = expected + forward + 1.
        backward, forward = server.dynamic_tier3_bounds(s)
        recovered_expected = captured["start"] + backward
        # Allow a small clamp tolerance (segments are bounded)
        assert abs(recovered_expected - expected) <= 1, (
            f"expected_seg = {recovered_expected} (recovered from scan range), "
            f"should be ≈ {expected} (anchored on seg 247 + 28s × {pace:.3f} segs/s)"
        )

    def test_max_jump_cap_enforced_even_with_corrupt_pace(self, monkeypatch):
        """Defense-in-depth: even if pace × Δt produces an absurd projection
        (e.g., ten times the normal rate due to bad pace_history), the
        MAX_RESCUE_FORWARD_JUMP cap prevents a runaway leap."""
        s, last_match_ts = self._scenario_state()
        # Corrupt the pace history to produce a 10× pace error.
        # 70 segs / 17.7s = ~3.95 segs/s. With Δt=28s, that gives
        # expected_seg = 247 + 28 * 3.95 = 358. Still capped at 247 + 60 = 307.
        s._pace_history = [
            (1180.0, 177),
            (1181.0, 181),
            (1182.0, 183),
            (1183.0, 184),
            (1184.0, 185),
            (1185.0, 186),
            (1186.0, 187),
            (1187.0, 188),
            (1188.0, 191),
            (1197.7, 247),  # 70 segs in 17.7s — ten times normal pace
        ]
        rescue_now = last_match_ts + 28.0

        captured = {}
        def fake_scan(transcription, start_idx, end_idx, threshold,
                      already_spoken=None):
            captured["start"] = start_idx
            captured["end"] = end_idx
            return None
        monkeypatch.setattr(emb_tier2, "tier2_match_in_range", fake_scan)
        monkeypatch.setattr(emb_tier2, "_session", MagicMock())

        server.try_emergency_rescue(s, "transcript", now=rescue_now)

        # Recover expected_seg from the scan range
        backward, forward = server.dynamic_tier3_bounds(s)
        recovered_expected = captured["start"] + backward
        # Cap is current_pos (248) + MAX_RESCUE_FORWARD_JUMP (60) = 308.
        # Or projection_anchor_seg (247) + 60 = 307. We use max(248, 247)=248
        # in the implementation, so cap = 308.
        max_allowed = max(s.current_pos, s._projection_anchor_seg) + \
            server.MAX_RESCUE_FORWARD_JUMP
        assert recovered_expected <= max_allowed, (
            f"expected_seg={recovered_expected} exceeds the safety cap "
            f"({max_allowed}). The MAX_RESCUE_FORWARD_JUMP guard failed."
        )
