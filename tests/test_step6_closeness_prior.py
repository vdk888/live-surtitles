"""Step 6 — T1.5 Phase 2 closeness-prior rescoring (2026-05-11).

Phase 2 spec (per MATCHER_AUDIT_2026-05-10.md):

    For each candidate (seg_idx, t1_score):
        distance = |seg_idx - expected_seg|
        prior    = exp(-(distance / tau)**2)
        score'   = t1_score * (alpha + beta * prior)

Pins:
    1. Gaussian prior values at distance 0, tau, 2*tau, 3*tau, infinity.
    2. Symmetric: prior(+d) == prior(-d).
    3. Numerical stability for very large distances (no overflow,
       returns 0.0 not NaN).
    4. Rescoring multiplier at distance 0 == alpha + beta.
    5. Rescoring multiplier at infinity == alpha.
    6. Reordering: when two candidates have equal T1 score, the one
       closer to expected_seg wins.
    7. Edge cases: empty input -> empty output; expected_seg=None ->
       identity transform.
    8. Sanity cases:
       - alpha=1, beta=0 -> rescored == t1_score (no prior contribution).
       - alpha=0, beta=1 -> rescored == t1_score * prior (pure prior).
    9. Integration: with flag ON + expected_seg set + 2 candidates with
       similar T1 scores, the closer one wins after rerank.
"""
from __future__ import annotations

import math

import pytest

import server
from t1_rerank import closeness_prior, rerank_candidates


# ── 1. Gaussian prior — pure math ─────────────────────────────────────


def test_prior_at_distance_zero_is_one():
    assert closeness_prior(0, tau=5.0) == pytest.approx(1.0, abs=1e-12)


def test_prior_at_distance_tau_is_one_over_e():
    """exp(-1) ≈ 0.3679."""
    assert closeness_prior(5.0, tau=5.0) == pytest.approx(math.exp(-1.0), abs=1e-9)
    assert closeness_prior(3.0, tau=3.0) == pytest.approx(math.exp(-1.0), abs=1e-9)


def test_prior_at_2tau_is_one_over_e_squared():
    """exp(-4) ≈ 0.01832."""
    assert closeness_prior(10.0, tau=5.0) == pytest.approx(math.exp(-4.0), abs=1e-9)


def test_prior_at_3tau_is_near_zero():
    """exp(-9) ≈ 1.234e-4 — small but not zero."""
    p = closeness_prior(15.0, tau=5.0)
    assert 0 < p < 1e-3
    assert p == pytest.approx(math.exp(-9.0), abs=1e-9)


def test_prior_symmetric_positive_and_negative():
    """The closeness prior depends on |distance| via the square."""
    for d in (1.0, 3.5, 7.0, 12.3, 100.0):
        assert closeness_prior(d, tau=5.0) == pytest.approx(
            closeness_prior(-d, tau=5.0), abs=1e-12
        ), f"Asymmetry at d={d}"


def test_prior_far_distance_numerical_stability():
    """Very large distances must return 0.0 cleanly — no overflow/NaN."""
    for d in (1000.0, 1e6, 1e12):
        p = closeness_prior(d, tau=5.0)
        assert p == 0.0
        assert not math.isnan(p)
        assert p >= 0.0


def test_prior_with_zero_tau_is_step_function():
    """Degenerate config: tau=0 -> only distance 0 is non-zero."""
    assert closeness_prior(0, tau=0.0) == 1.0
    assert closeness_prior(1, tau=0.0) == 0.0
    assert closeness_prior(-1, tau=0.0) == 0.0


# ── 2. Rescoring multiplier shape ─────────────────────────────────────


def test_multiplier_at_distance_zero_equals_alpha_plus_beta():
    """Defaults alpha=0.5, beta=0.5 -> multiplier(0) = 1.0."""
    candidates = [(10, 0.80)]
    out = rerank_candidates(candidates, "x", None,
                            expected_seg=10, alpha=0.5, beta=0.5, tau=5.0)
    # multiplier = 0.5 + 0.5 * 1.0 = 1.0 -> score unchanged
    assert out[0][1] == pytest.approx(0.80, abs=1e-9)
    # Verify with non-default alpha+beta
    out2 = rerank_candidates(candidates, "x", None,
                             expected_seg=10, alpha=0.3, beta=0.4, tau=5.0)
    assert out2[0][1] == pytest.approx(0.80 * (0.3 + 0.4), abs=1e-9)


def test_multiplier_at_infinity_equals_alpha():
    """At distance >> tau, prior -> 0, so multiplier -> alpha."""
    candidates = [(1000, 0.80)]
    out = rerank_candidates(candidates, "x", None,
                            expected_seg=0, alpha=0.5, beta=0.5, tau=5.0)
    # multiplier = 0.5 + 0.5 * ~0 = ~0.5
    assert out[0][1] == pytest.approx(0.40, abs=1e-6)


def test_multiplier_alpha_one_beta_zero_is_identity_score():
    """alpha=1, beta=0 -> score' = t1_score regardless of distance."""
    candidates = [(0, 0.7), (50, 0.9), (200, 0.6)]
    out = rerank_candidates(candidates, "x", None,
                            expected_seg=10, alpha=1.0, beta=0.0, tau=5.0)
    # Scores unchanged; order is by descending score: 0.9, 0.7, 0.6
    assert sorted(out, key=lambda x: x[0]) == [
        (0, pytest.approx(0.7)),
        (50, pytest.approx(0.9)),
        (200, pytest.approx(0.6)),
    ]
    # And sorted by score descending
    assert [s for _, s in out] == sorted([s for _, s in out], reverse=True)


def test_multiplier_alpha_zero_beta_one_is_pure_prior():
    """alpha=0, beta=1 -> score' = t1_score * prior."""
    candidates = [(10, 0.80)]
    # at expected_seg=10, distance=0, prior=1 -> score'=0.80
    out0 = rerank_candidates(candidates, "x", None,
                             expected_seg=10, alpha=0.0, beta=1.0, tau=5.0)
    assert out0[0][1] == pytest.approx(0.80, abs=1e-9)
    # at expected_seg=15 (distance=tau=5), prior=1/e -> score'=0.80/e
    out1 = rerank_candidates(candidates, "x", None,
                             expected_seg=15, alpha=0.0, beta=1.0, tau=5.0)
    assert out1[0][1] == pytest.approx(0.80 * math.exp(-1.0), abs=1e-9)


# ── 3. Reordering ─────────────────────────────────────────────────────


def test_reorders_equal_scores_by_closeness():
    """Two candidates with EQUAL T1 score: closer to expected_seg wins."""
    # expected_seg=10. seg=12 is closer than seg=30.
    candidates = [(30, 0.75), (12, 0.75)]
    out = rerank_candidates(candidates, "x", None,
                            expected_seg=10, alpha=0.5, beta=0.5, tau=5.0)
    assert out[0][0] == 12, f"Closer candidate must win, got {out}"
    assert out[1][0] == 30


def test_reorders_when_prior_overpowers_small_score_gap():
    """Large prior boost flips order when T1 scores are similar."""
    # seg=10 is right ON expected_seg with weaker raw score.
    # seg=50 is far away with stronger raw score.
    candidates = [(50, 0.80), (10, 0.70)]
    # multiplier(seg=50, expected=10) = 0.5 + 0.5*exp(-(40/5)**2) ≈ 0.5
    #   -> 0.80 * 0.5 = 0.40
    # multiplier(seg=10, expected=10) = 0.5 + 0.5*1 = 1.0
    #   -> 0.70 * 1.0 = 0.70
    # The close one wins after rerank.
    out = rerank_candidates(candidates, "x", None,
                            expected_seg=10, alpha=0.5, beta=0.5, tau=5.0)
    assert out[0][0] == 10, f"Close candidate should outscore far one, got {out}"


def test_preserves_order_when_no_close_one_is_closer():
    """Best T1 score should also win when it is the closest."""
    candidates = [(10, 0.80), (50, 0.70)]
    out = rerank_candidates(candidates, "x", None,
                            expected_seg=10, alpha=0.5, beta=0.5, tau=5.0)
    assert out[0][0] == 10


# ── 4. Edge cases ─────────────────────────────────────────────────────


def test_empty_candidates_returns_empty():
    assert rerank_candidates([], "x", None, expected_seg=10) == []


def test_expected_seg_none_returns_identity_copy():
    """No anchor available (pre-show) -> return candidates unchanged."""
    inp = [(3, 0.9), (5, 0.85), (12, 0.7)]
    out = rerank_candidates(inp, "x", None, expected_seg=None)
    assert out == inp
    # Defensive copy: mutating output must not affect input
    out.append((99, 0.1))
    assert inp == [(3, 0.9), (5, 0.85), (12, 0.7)]


def test_expected_seg_none_works_at_defaults_with_no_kwargs():
    """Step 5 call signature (positional only) must still work."""
    inp = [(3, 0.9)]
    out = rerank_candidates(inp, "x", None)
    assert out == inp


def test_no_negative_scores_anywhere():
    """T1 scores are non-negative; reranked scores must be too."""
    candidates = [(seg, 0.6 + 0.01 * seg) for seg in range(20)]
    out = rerank_candidates(candidates, "x", None,
                            expected_seg=10, alpha=0.5, beta=0.5, tau=5.0)
    for _, s in out:
        assert s >= 0.0, f"Negative score after rerank: {s}"


def test_handles_very_far_candidates_no_overflow():
    """Very far candidates rescore cleanly to alpha * t1_score (no NaN)."""
    candidates = [(0, 0.8), (10_000, 0.8)]
    out = rerank_candidates(candidates, "x", None,
                            expected_seg=0, alpha=0.5, beta=0.5, tau=5.0)
    for _, s in out:
        assert not math.isnan(s)
        assert s >= 0.0
    # The far one's score: 0.8 * 0.5 = 0.40 exactly (prior == 0).
    far_score = next(s for i, s in out if i == 10_000)
    assert far_score == pytest.approx(0.40, abs=1e-9)


def test_preserves_segment_indices():
    """Rerank must not invent new segment indices."""
    inp = [(3, 0.9), (5, 0.85), (12, 0.7), (1, 0.6), (8, 0.55)]
    out = rerank_candidates(inp, "x", None,
                            expected_seg=10, alpha=0.5, beta=0.5, tau=5.0)
    assert sorted(i for i, _ in out) == sorted(i for i, _ in inp)
    assert len(out) == len(inp)


def test_output_sorted_descending():
    """Output list MUST be sorted by score descending."""
    inp = [(3, 0.9), (5, 0.85), (12, 0.7), (1, 0.6), (8, 0.55), (20, 0.75)]
    out = rerank_candidates(inp, "x", None,
                            expected_seg=4, alpha=0.5, beta=0.5, tau=5.0)
    scores = [s for _, s in out]
    assert scores == sorted(scores, reverse=True), (
        f"Output not sorted desc: {scores}"
    )


# ── 5. Config knobs in shipped config.json ────────────────────────────


def test_default_config_has_phase2_knobs():
    """Shipped config.json must have the three Phase 2 knobs at expected
    defaults so the flag-on path is well-defined.
    """
    import json
    from pathlib import Path
    cfg_path = Path(__file__).parent.parent / "config.json"
    with cfg_path.open() as f:
        cfg = json.load(f)
    assert cfg.get("t1_rerank_alpha") == 0.5
    assert cfg.get("t1_rerank_beta") == 0.5
    # 2026-05-11 tune: tau widened 5.0 → 10.0 after the full-show 1× replay
    # at tau=5 showed the closeness prior too aggressive over a 75-min show
    # (expected_seg drifts as pace projection accumulates error; tau=5 then
    # over-penalizes correct candidates 5-8 segs from a wrong expected_seg).
    # Sweep ran at tau=5 on isolated regions (warm pre-positioned matcher,
    # short slices) where drift was negligible; full-show needs the wider
    # radius. Joris-validated via live operator monitoring on the May 8
    # show replay: "runs the whole show without intervention".
    assert cfg.get("t1_rerank_tau") == 10.0
    # alpha + beta == 1.0 (recommended convention: at-zero multiplier = 1.0)
    assert (cfg.get("t1_rerank_alpha") + cfg.get("t1_rerank_beta")) == pytest.approx(1.0)
    # Production default (2026-05-11 sweep): closeness prior ON because
    # the sweep confirmed it's the only reform-sprint win.
    assert cfg.get("t1_rerank_enabled") is True


# ── 6. Integration: full rerank pipeline with flag ON ─────────────────


@pytest.fixture
def reset_state():
    """Reset global state to a clean baseline."""
    prev_pos = server.state.current_pos
    prev_streak = server.state.no_match_count
    prev_token_freq = dict(server.state.token_freq)
    prev_rare = server.state.rare_threshold
    server.state.current_pos = 0
    server.state.no_match_count = 0
    server.state.token_freq = {}
    server.state.rare_threshold = 0
    try:
        yield
    finally:
        server.state.current_pos = prev_pos
        server.state.no_match_count = prev_streak
        server.state.token_freq = prev_token_freq
        server.state.rare_threshold = prev_rare


def test_integration_pipeline_reorders_with_closeness(reset_state):
    """End-to-end: topk + rerank reorders when expected_seg favors a
    closer candidate over a slightly-higher raw T1 winner.

    The Step 5 foundation guaranteed `find_match_topk` returns up to k
    candidates sorted by T1 score desc. Here we feed two segments that
    BOTH match the transcription well, place expected_seg at the LATER
    one (so closeness pushes it up), and verify the rerank picks it.
    """
    from server import Segment, find_match_topk

    segs = [
        Segment(id=0, fr="le soleil brille fort aujourd'hui", en="x"),  # 0
        Segment(id=1, fr="rien à voir avec autre chose", en="x"),       # 1
        Segment(id=2, fr="le soleil brille fort aujourd'hui", en="x"),  # 2 — duplicate
    ]
    server.state.current_pos = 0
    server.state.no_match_count = 0
    fr_text = "le soleil brille fort aujourd'hui"
    candidates = find_match_topk(fr_text, segs, 0, k=5)
    # Both seg=0 (skip 0) and seg=2 (skip 2) should match.
    indices = {i for i, _ in candidates}
    assert 0 in indices and 2 in indices, (
        f"Fixture broken: expected seg 0 and seg 2 in candidates, got {indices}"
    )

    # With expected_seg=2 and strong prior, seg=2 should win the rerank
    # even if seg=0 had a slightly higher raw T1 score (forward bias).
    out = rerank_candidates(candidates, fr_text, server.state,
                            expected_seg=2,
                            alpha=0.5, beta=0.5, tau=2.0)
    assert out[0][0] == 2, (
        f"Closeness prior at expected_seg=2 should pick seg 2, got {out}"
    )

    # Conversely, expected_seg=0 should keep seg=0 winning.
    out2 = rerank_candidates(candidates, fr_text, server.state,
                             expected_seg=0,
                             alpha=0.5, beta=0.5, tau=2.0)
    assert out2[0][0] == 0


def test_integration_expected_seg_none_keeps_topk_order(reset_state):
    """When expected_seg is None (pre-anchor), rerank is identity, so
    top-1 equals the raw T1 winner."""
    from server import Segment, find_match_topk

    segs = [
        Segment(id=0, fr="le soleil brille fort aujourd'hui", en="x"),
        Segment(id=1, fr="rien à voir", en="x"),
    ]
    server.state.current_pos = 0
    server.state.no_match_count = 0
    candidates = find_match_topk("le soleil brille fort aujourd'hui", segs, 0, k=5)
    out = rerank_candidates(candidates, "x", server.state, expected_seg=None,
                            alpha=0.5, beta=0.5, tau=5.0)
    assert list(out) == list(candidates)
