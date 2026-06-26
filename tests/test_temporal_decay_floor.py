"""Step 2 — temporal_decay_floor helper (2026-05-11).

Mirrors `anti_skip_floor`'s decay shape on a generic acceptance
threshold so T2 and T3 floors relax with cascade depth. Pins:

- cascade <= 0 returns base unchanged
- cascade = decay_full/2 returns the midpoint between base and soft_floor
- cascade = decay_full saturates at soft_floor
- cascade > decay_full still clamped at soft_floor
- base <= soft_floor returns base unchanged (never RAISE a threshold)
- flag tier_threshold_decay_enabled=False short-circuits to base (no-op)
- monotonic non-increasing in cascade (never goes UP)
- defaults: decay_full=20, soft_floor=0.50 — matches anti_skip_floor's
  DECAY_FULL=20 and is 0.05 below anti_skip_floor's SOFT_FLOOR=0.55
  (T2/T3 have a distance ramp layered on top — the AT-ANCHOR floor
  can sit lower without compromising far-jump candidates).
"""
import pytest

import server
from server import temporal_decay_floor


# Defaults pinned by the helper's signature; assert these so test
# intent stays obvious when defaults change.
DEFAULT_DECAY_FULL = 20.0
DEFAULT_SOFT_FLOOR = 0.50


# ── Fixture: ensure feature flag is ON for every test except the
#    explicit "flag off" test. The flag default is True at module
#    import, but config.json reads can mutate CFG mid-test.
@pytest.fixture(autouse=True)
def _enable_decay_flag():
    prev = server.CFG.get("tier_threshold_decay_enabled", True)
    server.CFG["tier_threshold_decay_enabled"] = True
    try:
        yield
    finally:
        server.CFG["tier_threshold_decay_enabled"] = prev


# ── 1. cascade == 0 returns base unchanged ────────────────────────────

def test_cascade_zero_returns_base():
    assert temporal_decay_floor(0.55, 0) == pytest.approx(0.55)
    assert temporal_decay_floor(0.72, 0) == pytest.approx(0.72)
    # Defensive: negative cascade treated as cascade=0
    assert temporal_decay_floor(0.55, -5) == pytest.approx(0.55)


# ── 2. cascade == decay_full saturates at soft_floor ──────────────────

def test_cascade_full_saturates_at_soft_floor():
    """At cascade = decay_full (default 20), the floor reaches
    soft_floor (default 0.50)."""
    assert temporal_decay_floor(0.72, 20) == pytest.approx(DEFAULT_SOFT_FLOOR)
    assert temporal_decay_floor(0.55, 20) == pytest.approx(DEFAULT_SOFT_FLOOR)


def test_cascade_above_full_clamped():
    """Past decay_full the curve clamps — no overshoot below soft_floor."""
    for cascade in (21, 25, 50, 100, 1000):
        assert temporal_decay_floor(0.72, cascade) == pytest.approx(
            DEFAULT_SOFT_FLOOR
        ), f"cascade={cascade} should clamp at soft_floor"


# ── 3. cascade = decay_full/2 returns the midpoint ────────────────────

def test_cascade_midpoint_linear_interpolation():
    """Halfway through the decay window the floor sits halfway between
    base and soft_floor.

    base=0.72, soft_floor=0.50 → midpoint = (0.72 + 0.50)/2 = 0.61
    base=0.55, soft_floor=0.50 → midpoint = (0.55 + 0.50)/2 = 0.525
    """
    assert temporal_decay_floor(0.72, 10) == pytest.approx(0.61)
    assert temporal_decay_floor(0.55, 10) == pytest.approx(0.525)


def test_quarter_progress():
    """Quarter-progress: progress = 5/20 = 0.25.
    base=0.72 → 0.72 + (0.50 - 0.72) * 0.25 = 0.665
    """
    assert temporal_decay_floor(0.72, 5) == pytest.approx(0.665)


# ── 4. base <= soft_floor returns base unchanged ──────────────────────

def test_base_at_soft_floor_no_decay():
    """When base equals soft_floor there's no room to decay — return
    base unchanged regardless of cascade."""
    for cascade in (0, 5, 10, 20, 50):
        assert temporal_decay_floor(0.50, cascade) == pytest.approx(0.50)


def test_base_below_soft_floor_returns_base():
    """Defensive: if a caller passes a base lower than soft_floor we
    return base, never the higher soft_floor (we never RAISE)."""
    for cascade in (0, 5, 10, 20, 50):
        assert temporal_decay_floor(0.40, cascade) == pytest.approx(0.40)
        assert temporal_decay_floor(0.30, cascade) == pytest.approx(0.30)


# ── 5. Feature flag — when OFF, helper is a no-op ─────────────────────

def test_flag_disabled_returns_base(monkeypatch):
    """tier_threshold_decay_enabled=False short-circuits to base
    regardless of cascade. Enables A/B comparison against the old flat
    threshold behavior."""
    monkeypatch.setitem(server.CFG, "tier_threshold_decay_enabled", False)
    for cascade in (0, 5, 10, 20, 50):
        assert temporal_decay_floor(0.72, cascade) == pytest.approx(0.72), (
            f"flag-off must return base unchanged at cascade={cascade}"
        )
        assert temporal_decay_floor(0.55, cascade) == pytest.approx(0.55)


# ── 6. Monotonicity — never goes UP as cascade grows ──────────────────

def test_monotonic_nonincreasing_in_cascade():
    """Holding base fixed, increasing cascade can only LOWER the floor
    (or keep it equal) — never raise it. Same invariant as
    anti_skip_floor."""
    for base in (0.55, 0.65, 0.72, 0.85):
        prev = temporal_decay_floor(base, 0)
        for cascade in range(1, 30):
            curr = temporal_decay_floor(base, cascade)
            assert curr <= prev + 1e-9, (
                f"floor went UP at base={base} cascade={cascade}: "
                f"{prev} -> {curr}"
            )
            prev = curr


# ── 7. Custom decay_full / soft_floor parameters ──────────────────────

def test_custom_decay_full():
    """Custom decay_full=10: half-progress at cascade=5."""
    # base=0.72, decay_full=10, midpoint at cascade=5
    assert temporal_decay_floor(0.72, 5, decay_full=10) == pytest.approx(0.61)
    # saturate at cascade=10
    assert temporal_decay_floor(0.72, 10, decay_full=10) == pytest.approx(
        DEFAULT_SOFT_FLOOR
    )


def test_custom_soft_floor():
    """Custom soft_floor=0.40 lets the curve go lower."""
    assert temporal_decay_floor(
        0.72, 20, soft_floor=0.40
    ) == pytest.approx(0.40)
    # midpoint between 0.72 and 0.40 is 0.56
    assert temporal_decay_floor(
        0.72, 10, soft_floor=0.40
    ) == pytest.approx(0.56)


# ── 8. Concrete site values: T2_BASE and T3_BASE at typical cascades ─

def test_t2_base_at_typical_cascade_depths():
    """T2 fires from cascade>=3 to cascade<25. At the gate (3) and at
    the T3 handoff (24), pin the floor values so a future regression
    surfaces."""
    # T2_BASE = 0.55, soft_floor = 0.50, decay_full = 20
    # cascade=3 → 0.55 + (0.50 - 0.55) * 3/20 = 0.5425
    assert temporal_decay_floor(0.55, 3) == pytest.approx(0.5425)
    # cascade=24 → past decay_full → 0.50
    assert temporal_decay_floor(0.55, 24) == pytest.approx(0.50)


def test_t3_base_at_typical_cascade_depths():
    """T3 fires from cascade>=25. By that point decay is fully
    saturated (decay_full=20 < 25), so T3 always operates at
    soft_floor when the flag is enabled."""
    assert temporal_decay_floor(0.55, 25) == pytest.approx(0.50)
    assert temporal_decay_floor(0.55, 30) == pytest.approx(0.50)
    assert temporal_decay_floor(0.55, 100) == pytest.approx(0.50)
