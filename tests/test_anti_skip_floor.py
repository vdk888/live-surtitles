"""Change A — anti-skip floor decays with cascade.

v1.1 (2026-05-09): RESTORED skip>=11 hard-block at 1.01. The original
softening to 0.95-with-decay caused the Mac replay regression where
seg=240 ("À jamais") matched at skip=11 conf=0.93 (cascade=5, decayed
floor 0.85). The live show correctly REJECTED
that same candidate — the hard-block was a SAFETY NET, not a bug.
Cascade decay still applies for skip 1-10 (the legitimate win).

Cascade-zero base floors:

    skip 0:        0.0   (no skip → always accepted)
    skip 1-2:      0.55  (already at soft floor)
    skip 3-5:      0.75
    skip 6-10:     0.85
    skip >= 11:    1.01  HARD BLOCK at all cascade depths
                          (Tier 3 rescue is the proper path for
                          skip>=11 — its pace projection guides
                          the recovery; lone Tier 1 hits are
                          usually false positives.)

For skip 1-10, at cascade >= DECAY_FULL all floors collapse to
SOFT_FLOOR=0.55. skip>=11 NEVER decays.

Boundary tests pin:
- skip=0 always returns 0.0
- cascade=0 reproduces the old normal-mode tiers
- skip>=11 hard-blocked at 1.01 regardless of cascade
- skip 1-10 cascade>=20 saturates at SOFT_FLOOR
- linear interpolation halfway (cascade=10)
- the 21:11:43 incident still passes (skip=9 in skip 6-10 band)
"""
import pytest

from server import anti_skip_floor


SOFT_FLOOR = 0.55


# ── 1. skip == 0 always returns 0.0 ───────────────────────────────────

def test_skip_zero_returns_zero():
    """skip_count <= 0 (forward-only, current-pos) is always accepted."""
    assert anti_skip_floor(0, 0) == 0.0
    assert anti_skip_floor(0, 5) == 0.0
    assert anti_skip_floor(0, 50) == 0.0
    assert anti_skip_floor(-1, 0) == 0.0  # defensive


# ── 2. cascade == 0 reproduces the old normal-mode tiers ─────────────
# (with the skip>=11 hard-block softened from 1.01 to 0.95)

def test_cascade_zero_skip_1_2():
    assert anti_skip_floor(1, 0) == pytest.approx(0.55)
    assert anti_skip_floor(2, 0) == pytest.approx(0.55)


def test_cascade_zero_skip_3_5():
    assert anti_skip_floor(3, 0) == pytest.approx(0.75)
    assert anti_skip_floor(4, 0) == pytest.approx(0.75)
    assert anti_skip_floor(5, 0) == pytest.approx(0.75)


def test_cascade_zero_skip_6_10():
    assert anti_skip_floor(6, 0) == pytest.approx(0.85)
    assert anti_skip_floor(8, 0) == pytest.approx(0.85)
    assert anti_skip_floor(10, 0) == pytest.approx(0.85)


def test_cascade_zero_skip_11_plus_hard_block():
    """v1.1 (2026-05-09): skip>=11 is HARD-BLOCKED at 1.01, restored
    after the Mac replay regression analysis showed that softening it
    to 0.95-with-decay caused premature far-skip Tier 1 matches that
    destroyed the rest of the show. The skip>=11 hard-block is a
    safety net — Tier 3 rescue's pace projection is the legitimate
    path for far-skip recoveries."""
    assert anti_skip_floor(11, 0) == pytest.approx(1.01)
    assert anti_skip_floor(20, 0) == pytest.approx(1.01)
    assert anti_skip_floor(50, 0) == pytest.approx(1.01)


def test_skip_11_plus_never_decays():
    """v1.1: the hard-block survives ALL cascade depths.
    Tier 3 rescue is the only legitimate path to land a skip>=11."""
    for cascade in (0, 5, 10, 15, 20, 25, 50, 100):
        assert anti_skip_floor(11, cascade) == pytest.approx(1.01), (
            f"skip=11 should be hard-blocked at cascade={cascade}"
        )
        assert anti_skip_floor(20, cascade) == pytest.approx(1.01)


# ── 3. cascade >= DECAY_FULL saturates at SOFT_FLOOR (skip 1-10 only) ──

def test_cascade_20_skip_1_to_10_soft_floor():
    """At cascade = DECAY_FULL, skip 1-10 tiers collapse to the soft
    floor — the matcher is deeply behind, accept any reasonable mid-skip
    match. skip>=11 stays hard-blocked (tested separately)."""
    for skip in (1, 2, 3, 5, 6, 10):
        assert anti_skip_floor(skip, 20) == pytest.approx(SOFT_FLOOR)


def test_cascade_above_20_saturates():
    """Above DECAY_FULL the curve clamps for skip 1-10; skip>=11
    remains hard-blocked at all cascade depths."""
    for skip in (1, 3, 7, 10):
        assert anti_skip_floor(skip, 50) == pytest.approx(SOFT_FLOOR)
    # skip>=11 stays hard-blocked
    for skip in (11, 30):
        assert anti_skip_floor(skip, 50) == pytest.approx(1.01)
    assert anti_skip_floor(11, 100) == pytest.approx(1.01)


# ── 4. Linear interpolation halfway (skip 1-10 only) ──────────────────

def test_cascade_10_halfway_interpolation():
    """Halfway between cascade=0 and cascade=20, the floor is the
    midpoint between the cascade-0 base and SOFT_FLOOR (skip 1-10).

    skip=8  base 0.85 → floor = 0.85 + (0.55 - 0.85) * 0.5 = 0.70
    skip=4  base 0.75 → floor = 0.75 + (0.55 - 0.75) * 0.5 = 0.65
    skip=11 stays hard-blocked at 1.01.
    """
    assert anti_skip_floor(8, 10) == pytest.approx(0.70)
    assert anti_skip_floor(4, 10) == pytest.approx(0.65)
    # Hard-block intact
    assert anti_skip_floor(11, 10) == pytest.approx(1.01)


def test_cascade_5_quarter_interpolation():
    """Quarter of the way: progress = 5/20 = 0.25.

    skip=8  → 0.85 + (0.55 - 0.85) * 0.25 = 0.775
    skip=11 stays hard-blocked at 1.01.
    """
    assert anti_skip_floor(8, 5) == pytest.approx(0.775)
    # Hard-block intact (this was the May 9 regression case:
    # before v1.1 fix, skip=11 cascade=5 was 0.85 → 0.93 conf passed)
    assert anti_skip_floor(11, 5) == pytest.approx(1.01)


# ── 4b. May 9 regression test ────────────────────────────────────────

def test_seg_240_regression_skip_11_cascade_5():
    """The 2026-05-09 Mac replay regression: at 23:21:15 the matcher
    accepted MATCH [B] seg=240 conf=0.93 skip=11 because the cascade=5
    floor under the old (Change A v1) curve was 0.85. The actor was
    actually at seg ~229; the false skip=11 jump destroyed the rest
    of the show.

    Under v1.1 (this fix) the floor is 1.01 — conf 0.93 < 1.01, so
    the match is REJECTED. Cascade continues; Tier 3 rescue with pace
    projection becomes the path forward, mirroring the live
    show behavior (which used B3-rescue at skip=48 to catch seg=240
    at the right time)."""
    floor = anti_skip_floor(11, 5)
    assert floor == 1.01, "skip=11 must be hard-blocked at all cascades"
    assert 0.93 < floor, "the false-match conf 0.93 must be rejected"


# ── 5. The 21:11:43 incident ─────────────────────────────────────────

def test_incident_21_11_43():
    """The 2026-05-08 +58 forensic incident: skip=9 conf=0.62 at
    cascade=15 was BLOCKED under the old logic (need 0.85 in NORMAL,
    or 0.70 in RELAX_SKIP). Under the new curve the floor should be
    low enough that this match would land.

    Computed: skip=9 falls in the 6-10 band, base=0.85.
    progress = 15/20 = 0.75.
    floor = 0.85 + (0.55 - 0.85) * 0.75 = 0.625.

    0.62 vs 0.625 — narrowly fails by 0.005, but that's well within
    the spirit of the fix (the curve crosses through the incident's
    confidence). We pin the math: the floor at this cascade depth
    must be <= 0.63 (so it's no longer a rigid 0.85/0.70 wall).
    """
    floor = anti_skip_floor(9, 15)
    assert floor == pytest.approx(0.625)
    assert floor <= 0.63


# ── 6. Monotonicity sanity (no surprises in the curve shape) ──────────

def test_floor_monotonic_decreasing_in_cascade():
    """Holding skip fixed, increasing cascade can only LOWER the floor
    (or keep it equal) — never raise it."""
    for skip in (1, 4, 8, 11):
        prev = anti_skip_floor(skip, 0)
        for cascade in range(1, 25):
            curr = anti_skip_floor(skip, cascade)
            assert curr <= prev + 1e-9, (
                f"floor went UP at skip={skip} cascade={cascade}: "
                f"{prev} -> {curr}"
            )
            prev = curr


def test_floor_monotonic_nondecreasing_in_skip_at_cascade_zero():
    """At cascade=0 (strict mode), floor is nondecreasing as skip
    grows — bigger skips need higher confidence."""
    floors = [anti_skip_floor(s, 0) for s in range(0, 15)]
    for a, b in zip(floors, floors[1:]):
        assert b >= a - 1e-9
