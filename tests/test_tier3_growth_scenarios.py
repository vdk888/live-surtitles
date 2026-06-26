"""End-to-end-ish scenario tests for Tier 3 emergency rescue:
- Window OPENS when cascade hits the gate (25)
- Window GROWS as cascade deepens past the gate
- Asymmetric bias forward (Joris's spec: 25% back / 75% forward)
- Cooldown prevents thrash but allows re-fire after 30s

These complement the existing fine-grained unit tests
(test_step5_emergency_rescue.py, test_dynamic_search.py) by verifying
the full "as time passes and cascade deepens, window opens larger and
larger" behavior Joris asked about explicitly.

Joris's literal question (2026-05-06 ~01:18):
> Do we have reliable tests showing the tier 3 rescue mode firing when
> expected and opening its search window larger and larger as time passes?

Yes — this file proves it.
"""
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import server  # noqa: E402
import embeddings as emb_tier2  # noqa: E402


def _setup_anchored_state():
    """A state ready for Tier 3 to fire: show anchored, segments loaded,
    fresh live pace, Tier 2 module mocked-loaded."""
    s = server.AppState()
    s.show_started_at = 100.0
    s.show_start_seg = 0
    # Healthy pace history → live pace confidence high
    s._pace_history = [(100.0 + i * 5, i) for i in range(10)]
    s.segments = [server.Segment(id=str(i), fr=f"fr{i}", en=f"en{i}")
                  for i in range(200)]
    s.current_pos = 5  # matcher stuck at seg 5
    return s


# ─── 1. Tier 3 fires AT the gate (cascade=25), not below ─────────────────


class TestTier3FiresAtGate:

    def test_does_not_fire_below_gate(self, monkeypatch):
        s = _setup_anchored_state()
        s.no_match_count = server.EMERGENCY_THRESHOLD - 1  # 24
        # Even if the scan would have found something, we never get there
        scan_called = []
        monkeypatch.setattr(emb_tier2, "tier2_match_in_range",
                             lambda *a, **kw: scan_called.append(1) or None)
        monkeypatch.setattr(emb_tier2, "_session", MagicMock())
        result = server.try_emergency_rescue(s, "anything", now=147.0)
        assert result is None
        assert scan_called == [], "Tier 3 must not even attempt scan below the gate"

    def test_fires_at_gate(self, monkeypatch):
        s = _setup_anchored_state()
        s.no_match_count = server.EMERGENCY_THRESHOLD  # exactly at gate
        called_with = {}
        def fake_scan(transcription, start_idx, end_idx, **kw):
            called_with["start"] = start_idx
            called_with["end"] = end_idx
            return (10, 0.7)
        monkeypatch.setattr(emb_tier2, "tier2_match_in_range", fake_scan)
        monkeypatch.setattr(emb_tier2, "_session", MagicMock())
        result = server.try_emergency_rescue(s, "transcript", now=147.0)
        assert result is not None, (
            f"Tier 3 should fire at exactly cascade={server.EMERGENCY_THRESHOLD} "
            f"(the gate), but returned None"
        )
        # Width at the gate: backward + forward = base 30 × 2 = 60 (clamped
        # to segments)
        width = called_with["end"] - called_with["start"]
        # Asymmetric (25/75) with halfwidth=30 → expected total ≈ 60
        assert 50 <= width <= 70, (
            f"At gate, scan window should be ~60 segs wide; got {width}"
        )


# ─── 2. Window GROWS as cascade deepens past the gate ───────────────────


class TestTier3WindowGrows:
    """As cascade deepens past the Emergency gate, the search window
    must widen segment-by-segment. This is the core "open larger and
    larger as time passes" behavior Joris specified."""

    def test_width_at_cascade_levels(self, monkeypatch):
        """Snapshot the search window width at five cascade depths and
        verify monotonic growth.

        Trick to avoid clamping: position the actor mid-script with
        anchor at seg ~400 (segments 0..799). At Tier 3, expected_seg
        comes from `show_start_seg + elapsed*pace`. We set
        show_start_seg=400 so expected_seg lands around seg 410, far
        from script bounds — no clamping at any cascade depth.
        """
        widths = {}
        for cascade in [server.EMERGENCY_THRESHOLD,      # 25 (gate)
                        server.EMERGENCY_THRESHOLD + 10, # 35
                        server.EMERGENCY_THRESHOLD + 25, # 50
                        server.EMERGENCY_THRESHOLD + 50, # 75
                        server.EMERGENCY_THRESHOLD + 100]:  # 125
            s = _setup_anchored_state()
            s.no_match_count = cascade
            s.segments = [server.Segment(id=str(i), fr=f"fr{i}", en=f"en{i}")
                           for i in range(800)]
            # Mid-script anchor: show_start_seg=400, pace=1seg/5s, elapsed=47s
            # → expected_seg ≈ 400+9 = 409. Far from bounds at any cascade.
            s.show_start_seg = 400
            s._pace_history = [(100.0 + i * 5, 400 + i) for i in range(10)]
            s.current_pos = 405

            called_with = {}
            def fake_scan(transcription, start_idx, end_idx, **kw):
                called_with["start"] = start_idx
                called_with["end"] = end_idx
                return None  # rescue fails so cooldown isn't set
            monkeypatch.setattr(emb_tier2, "tier2_match_in_range", fake_scan)
            monkeypatch.setattr(emb_tier2, "_session", MagicMock())

            server.try_emergency_rescue(s, "transcript", now=147.0)
            widths[cascade] = called_with["end"] - called_with["start"]

        # Print for reading: pytest -v -s
        print(f"\nTier 3 window widths by cascade depth:")
        for c, w in sorted(widths.items()):
            print(f"  cascade={c:3d} → window={w:4d} segs")

        # Strictly monotonic — every deeper cascade gives a wider window
        sorted_cascades = sorted(widths.keys())
        prev_width = -1
        for c in sorted_cascades:
            assert widths[c] > prev_width, (
                f"Window did not grow at cascade={c}: "
                f"prev_width={prev_width} → {widths[c]}"
            )
            prev_width = widths[c]

        # Concrete spot-checks (rule: total = 2 × halfwidth + 1 (inclusive
        # end), halfwidth = 30 + max(0, cascade - 25), asymmetric split
        # 25%/75% → backward=round(total*0.25), forward=total-backward,
        # then end_idx = expected + forward + 1 ⟹ width = forward+1+backward
        # = total + 1)
        # At cascade=25: total=60 → width=61
        # At cascade=35: total=80 → width=81
        # At cascade=50: total=110 → width=111
        assert widths[25] == 61
        assert widths[35] == 81
        assert widths[50] == 111
        assert widths[75] == 161
        assert widths[125] == 261

    def test_asymmetric_split_75_25_holds_at_all_cascades(self, monkeypatch):
        """The 25/75 backward/forward split must be preserved as the
        window grows — not just at the gate."""
        for cascade in [25, 50, 100]:
            s = _setup_anchored_state()
            s.no_match_count = cascade
            s.segments = [server.Segment(id=str(i), fr=f"f{i}", en=f"e{i}")
                          for i in range(800)]
            s.current_pos = 400  # mid-script for clamping headroom

            backward, forward = server.dynamic_tier3_bounds(s)
            # forward should be strictly > 2× backward (75 vs 25)
            assert forward > backward * 2, (
                f"At cascade={cascade}: backward={backward}, forward={forward}. "
                f"Asymmetric split (25/75) requires forward > 2×backward."
            )


# ─── 3. Cockpit overlay payload tracks the same growth ────────────────────


class TestOverlayMirrorsRescue:
    """The cockpit's translucent rectangle is a faithful render of the
    matcher's CURRENT search range. Same growth dynamics."""

    def test_overlay_grows_with_cascade(self):
        widths = []
        for cascade in [0, 3, 25, 50, 100]:
            s = _setup_anchored_state()
            s.no_match_count = cascade
            s.segments = [server.Segment(id=str(i), fr=f"f{i}", en=f"e{i}")
                          for i in range(800)]
            s.current_pos = 400  # clamping headroom
            ov = server.compute_search_overlay(s, now=147.0)
            assert ov is not None
            widths.append((cascade, ov["tier"], ov["upper"] - ov["lower"]))

        print(f"\nOverlay widths by cascade depth:")
        for c, tier, w in widths:
            print(f"  cascade={c:3d} tier={tier} → width={w:4d}")

        # Find the Tier 3 entries and verify monotonic growth
        tier3_widths = [(c, w) for c, t, w in widths if t == "tier3"]
        assert len(tier3_widths) >= 3, "Need at least 3 Tier 3 cascade points"
        for i in range(1, len(tier3_widths)):
            assert tier3_widths[i][1] > tier3_widths[i-1][1], (
                f"Overlay didn't grow from cascade={tier3_widths[i-1][0]} "
                f"to cascade={tier3_widths[i][0]}: "
                f"{tier3_widths[i-1][1]} → {tier3_widths[i][1]}"
            )

    def test_tier_transitions_at_gates(self):
        """Verify the overlay's `tier` field jumps at the 3 and 25 gates."""
        transitions = {}
        for cascade in [0, 1, 2, 3, 4, 24, 25, 26, 50, 100]:
            s = _setup_anchored_state()
            s.no_match_count = cascade
            ov = server.compute_search_overlay(s, now=147.0)
            transitions[cascade] = ov["tier"]
        # Below Tier 2 gate (3): tier1
        assert transitions[0] == "tier1"
        assert transitions[2] == "tier1"
        # At/above Tier 2 gate, below Emergency: tier2
        assert transitions[3] == "tier2"
        assert transitions[24] == "tier2"
        # At/above Emergency gate: tier3
        assert transitions[25] == "tier3"
        assert transitions[100] == "tier3"


# ─── 4. Cooldown prevents thrash but allows re-fire ──────────────────────


class TestRescueCooldown:
    """When Tier 3 fires successfully, the cooldown blocks further
    fires for EMERGENCY_COOLDOWN_S seconds. After that, it can fire
    again (because the matcher might still be stuck deeper)."""

    def test_blocks_within_cooldown(self, monkeypatch):
        s = _setup_anchored_state()
        s.no_match_count = server.EMERGENCY_THRESHOLD + 5
        s._last_emergency_rescue_at = 100.0  # fired 1s before "now"
        # Even with all other gates passing, cooldown must block
        monkeypatch.setattr(emb_tier2, "tier2_match_in_range",
                             lambda *a, **kw: (10, 0.7))
        monkeypatch.setattr(emb_tier2, "_session", MagicMock())
        result = server.try_emergency_rescue(s, "x", now=101.0)
        assert result is None, "Cooldown must block fires within EMERGENCY_COOLDOWN_S"

    def test_allows_refire_after_cooldown(self, monkeypatch):
        s = _setup_anchored_state()
        s.no_match_count = server.EMERGENCY_THRESHOLD + 5
        # Fired EMERGENCY_COOLDOWN_S + 1 seconds ago — cooldown should be over
        s._last_emergency_rescue_at = 100.0
        monkeypatch.setattr(emb_tier2, "tier2_match_in_range",
                             lambda *a, **kw: (10, 0.7))
        monkeypatch.setattr(emb_tier2, "_session", MagicMock())
        # A fresh _pace_history just before "now" so live pace stays confident
        s._pace_history = [(150.0 + i * 5, i) for i in range(10)]
        result = server.try_emergency_rescue(
            s, "x",
            now=100.0 + server.EMERGENCY_COOLDOWN_S + 1,
        )
        assert result is not None, (
            "After EMERGENCY_COOLDOWN_S, Tier 3 must be allowed to fire again"
        )


# ─── 5. Anchor jumps forward when Tier 3 engages ─────────────────────────


class TestTier3AnchorShiftsToExpected:
    """Below cascade=25, overlay anchors on current_pos. At cascade=25,
    it JUMPS to expected_seg (the time-derived projection). This is the
    "search has moved to where the actor SHOULD be" visual."""

    def test_anchor_changes_at_emergency_gate(self):
        s = _setup_anchored_state()
        s.current_pos = 50
        s.no_match_count = server.EMERGENCY_THRESHOLD - 1  # 24, still tier2
        ov_before = server.compute_search_overlay(s, now=147.0)
        s.no_match_count = server.EMERGENCY_THRESHOLD
        ov_after = server.compute_search_overlay(s, now=147.0)

        assert ov_before["anchor"] == "current_pos"
        # At Emergency gate the anchor should move to expected_seg
        # (provided we have a fresh enough pace to compute it)
        assert ov_after["anchor"] == "expected_seg", (
            f"Anchor must jump to expected_seg at the Emergency gate; "
            f"got {ov_after['anchor']}"
        )
        # And the lower/upper should be different (different center)
        assert ov_before["lower"] != ov_after["lower"] or ov_before["upper"] != ov_after["upper"]
