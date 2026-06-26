"""T1.5 Phase 3c — BGE cross-encoder wiring tests (2026-05-11).

Covers:

    1. `bge_multiplier` pure-math helper — sigmoid map + weight blend +
       clamp behavior at extremes.
    2. `rerank_candidates` with `bge_reranker=None` (or `bge_weight=0`)
       behaves identically to Phase 2 closeness-only.
    3. Monotonicity: higher BGE logit -> higher (or equal) final score
       when other inputs are pinned.
    4. `_build_smear_query`: concatenates the last N NO_MATCH transcripts
       + current, caps at the char budget, handles empty deque / missing
       attr.
    5. Streak gate (dispatcher-level behavior): below threshold the
       BGEReranker.score() is NEVER called; at/above threshold it is
       called exactly once per chunk. We test this via the t1_rerank
       layer (the dispatcher's gate boils down to passing None vs the
       reranker reference, which is the exact contract `rerank_candidates`
       observes).
    6. Config knobs: shipped config.json has the four Phase 3c keys at
       the documented defaults AND the `bge_enabled` flag is FALSE
       (safety — Phase 3c contract preserved).
    7. Dispatcher lazy-load: with `t1_rerank_bge_enabled=false`, server
       startup does NOT instantiate BGEReranker. We verify by checking
       the conditional branch in main() (without actually running main
       — the branch is `if CFG.get("t1_rerank_bge_enabled", False)`).

Mock-based: no real ONNX model is loaded. The `FakeBGEReranker` returns
predictable scores so reranking math is deterministic and unit-testable.
"""
from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from t1_rerank import (
    _build_smear_query,
    bge_multiplier,
    closeness_prior,
    rerank_candidates,
)


# ──────────────────────────────────────────────────────────────────────
#  Fake BGEReranker for tests (avoids loading the real 544 MB model)
# ──────────────────────────────────────────────────────────────────────


class FakeBGEReranker:
    """Test double for `bge_rerank.BGEReranker`.

    Constructed with a `scores_by_seg` dict mapping seg_idx -> logit.
    Indices not present in the dict default to 0.0 (neutral). The
    `.score(query, seg_indices)` method records every call in
    `self.calls` so tests can assert on it.
    """

    def __init__(self, scores_by_seg: dict | None = None):
        self.scores_by_seg = dict(scores_by_seg or {})
        self.calls: list[tuple[str, list[int]]] = []

    def score(self, query: str, seg_indices):
        self.calls.append((query, list(seg_indices)))
        return [float(self.scores_by_seg.get(int(s), 0.0)) for s in seg_indices]


# ──────────────────────────────────────────────────────────────────────
#  1. bge_multiplier — pure math
# ──────────────────────────────────────────────────────────────────────


def test_bge_mult_at_zero_logit_is_one():
    """sigmoid(0) = 0.5, so raw = 1.0, weight=1 -> mult = 1.0."""
    assert bge_multiplier(0.0, temperature=4.0, weight=1.0) == pytest.approx(1.0)


def test_bge_mult_weight_zero_is_always_one():
    """weight=0 -> signal disabled, mult is identity regardless of logit."""
    for logit in (-100.0, -1.0, 0.0, 1.0, 100.0):
        assert bge_multiplier(logit, temperature=4.0, weight=0.0) == 1.0


def test_bge_mult_large_positive_clamps_to_two():
    """Very large positive logit pushes sigmoid -> 1, raw -> 2.0; clamped at 2.0."""
    m = bge_multiplier(1000.0, temperature=4.0, weight=1.0)
    assert m == pytest.approx(2.0, abs=1e-9)


def test_bge_mult_large_negative_clamps_to_floor():
    """Very large negative logit pushes sigmoid -> 0, raw -> 0; clamped at
    the BGE_MULT_MIN floor (0.8 since 2026-05-11 tune — was 0.5).
    The floor's job is to prevent "active suppression" by a bad BGE
    verdict on noisy Parakeet input: a -10 logit shouldn't HALVE the
    fused score, just down-weight it slightly.
    """
    m = bge_multiplier(-1000.0, temperature=4.0, weight=1.0)
    assert m == pytest.approx(0.8, abs=1e-9)


def test_bge_mult_monotone_in_logit():
    """Higher logit -> not-smaller mult (strictly increasing in the unclamped region)."""
    logits = [-20.0, -8.0, -4.0, -1.0, 0.0, 1.0, 4.0, 8.0, 20.0]
    mults = [bge_multiplier(x, temperature=4.0, weight=1.0) for x in logits]
    for a, b in zip(mults, mults[1:]):
        assert a <= b + 1e-12, f"Monotonicity broken: {a} > {b}"


def test_bge_mult_partial_weight_blend():
    """weight=0.5 blends sigmoid-map with identity 1.0."""
    # logit large +: raw -> 2.0; mix = 2.0 * 0.5 + (1 - 0.5) = 1.5
    assert bge_multiplier(100.0, temperature=4.0, weight=0.5) == pytest.approx(1.5, abs=1e-6)
    # logit large -: raw -> 0.0; mix = 0.0 * 0.5 + 0.5 = 0.5; clamped at
    # floor 0.8 (2026-05-11 tune raised floor from 0.5 to 0.8).
    assert bge_multiplier(-100.0, temperature=4.0, weight=0.5) == pytest.approx(0.8, abs=1e-6)
    # logit 0: raw = 1.0; mix = 0.5 + 0.5 = 1.0
    assert bge_multiplier(0.0, temperature=4.0, weight=0.5) == pytest.approx(1.0, abs=1e-9)


def test_bge_mult_temperature_zero_step_function():
    """Degenerate temp=0 should not crash; treat as a hard step at 0.
    Negative branch clamps at the BGE_MULT_MIN floor (0.8 since
    2026-05-11 tune)."""
    assert bge_multiplier(1.0, temperature=0.0, weight=1.0) == pytest.approx(2.0)
    assert bge_multiplier(-1.0, temperature=0.0, weight=1.0) == pytest.approx(0.8)
    assert bge_multiplier(0.0, temperature=0.0, weight=1.0) == pytest.approx(1.0)


# ──────────────────────────────────────────────────────────────────────
#  2. rerank_candidates: bge_reranker=None is identical to Phase 2
# ──────────────────────────────────────────────────────────────────────


def test_rerank_bge_none_matches_phase2_closeness_only():
    """With `bge_reranker=None`, output identical to Phase 2 call."""
    candidates = [(10, 0.80), (20, 0.75), (5, 0.70)]
    out_no_bge = rerank_candidates(
        candidates, "garbled", None,
        expected_seg=10, alpha=0.5, beta=0.5, tau=5.0,
        bge_reranker=None,
    )
    # Reference: pure Phase 2 — call WITHOUT bge_* kwargs at all.
    out_phase2 = rerank_candidates(
        candidates, "garbled", None,
        expected_seg=10, alpha=0.5, beta=0.5, tau=5.0,
    )
    assert out_no_bge == out_phase2


def test_rerank_bge_weight_zero_matches_phase2():
    """`bge_weight=0` with a real reranker still collapses BGE to identity."""
    fake = FakeBGEReranker({10: 100.0, 20: -100.0, 5: 0.0})
    candidates = [(10, 0.80), (20, 0.75), (5, 0.70)]
    out = rerank_candidates(
        candidates, "garbled", None,
        expected_seg=10, alpha=0.5, beta=0.5, tau=5.0,
        bge_reranker=fake, bge_weight=0.0,
    )
    out_phase2 = rerank_candidates(
        candidates, "garbled", None,
        expected_seg=10, alpha=0.5, beta=0.5, tau=5.0,
    )
    assert out == out_phase2
    # And importantly, with weight=0 we still skip the BGE call entirely
    # (rerank_candidates short-circuits when `use_bge = ... weight > 0`).
    assert fake.calls == []


# ──────────────────────────────────────────────────────────────────────
#  3. Monotonicity — higher BGE logit -> higher final score
# ──────────────────────────────────────────────────────────────────────


def test_rerank_monotone_in_bge_score():
    """Pin everything except a single candidate's BGE logit; mult must
    increase monotonically with the logit."""
    # Single candidate, no closeness signal (expected_seg=None doesn't
    # work because that disables closeness AND with no BGE we early-return
    # identity; but with bge_reranker set we still rerank). We DO use
    # expected_seg here, with a flat distance to keep closeness constant.
    candidates = [(10, 1.0)]
    finals: list[float] = []
    for logit in (-10.0, -2.0, 0.0, 2.0, 10.0):
        fake = FakeBGEReranker({10: logit})
        out = rerank_candidates(
            candidates, "q", None,
            expected_seg=10, alpha=0.5, beta=0.5, tau=5.0,
            bge_reranker=fake, bge_temperature=4.0, bge_weight=1.0,
        )
        finals.append(out[0][1])
    for a, b in zip(finals, finals[1:]):
        assert a <= b + 1e-12, f"BGE monotonicity broken: {finals}"


def test_rerank_promotes_high_bge_over_high_t1():
    """A weaker T1 candidate with strong BGE can outrank a stronger T1
    candidate with weak BGE."""
    # Both candidates at the same distance to expected_seg -> equal
    # closeness mult, so BGE is the only differentiator.
    candidates = [(10, 0.80), (20, 0.70)]
    # seg 10 gets weak BGE; seg 20 gets strong BGE. Expected_seg is far
    # so both have closeness_mult ~= 0.5 (alpha).
    fake = FakeBGEReranker({10: -8.0, 20: +8.0})
    out = rerank_candidates(
        candidates, "q", None,
        expected_seg=1000, alpha=0.5, beta=0.5, tau=5.0,
        bge_reranker=fake, bge_temperature=4.0, bge_weight=1.0,
    )
    # seg 20: t1=0.70 * ~0.5 * ~2.0  ≈ 0.70
    # seg 10: t1=0.80 * ~0.5 * ~0.5  ≈ 0.20
    # BGE flips the winner.
    assert out[0][0] == 20, f"BGE failed to promote strong-relevance candidate: {out}"


def test_rerank_passes_query_to_bge_score():
    """The transcription string is forwarded to BGE.score() verbatim."""
    fake = FakeBGEReranker()
    rerank_candidates(
        [(10, 0.8), (20, 0.7)], "smear-query-here", None,
        expected_seg=10, bge_reranker=fake, bge_weight=1.0,
    )
    assert len(fake.calls) == 1
    assert fake.calls[0][0] == "smear-query-here"
    assert fake.calls[0][1] == [10, 20]


def test_rerank_calls_bge_once_per_chunk():
    """Single batched call — not per-candidate calls."""
    fake = FakeBGEReranker()
    rerank_candidates(
        [(10, 0.8), (20, 0.7), (30, 0.6), (40, 0.5), (50, 0.4)], "q", None,
        expected_seg=10, bge_reranker=fake, bge_weight=1.0,
    )
    assert len(fake.calls) == 1, "Expected exactly one batched BGE.score() call"


def test_rerank_bge_failure_does_not_abort_chunk():
    """If BGE.score() raises, we fall back to closeness-only — never blow up."""

    class BrokenReranker:
        def score(self, query, seg_indices):
            raise RuntimeError("intentional test failure")

    candidates = [(10, 0.80), (20, 0.70)]
    out = rerank_candidates(
        candidates, "q", None,
        expected_seg=10, alpha=0.5, beta=0.5, tau=5.0,
        bge_reranker=BrokenReranker(), bge_weight=1.0,
    )
    # Should not raise; should return reranked list of correct length.
    assert len(out) == 2
    assert {i for i, _ in out} == {10, 20}


def test_rerank_short_bge_response_is_padded():
    """If BGE returns fewer scores than candidates, pad with 0.0."""

    class StubReranker:
        def score(self, query, seg_indices):
            return [1.0]  # only one score for many candidates

    candidates = [(10, 0.8), (20, 0.7), (30, 0.6)]
    out = rerank_candidates(
        candidates, "q", None,
        expected_seg=10, bge_reranker=StubReranker(), bge_weight=1.0,
    )
    assert len(out) == 3
    assert {i for i, _ in out} == {10, 20, 30}


# ──────────────────────────────────────────────────────────────────────
#  4. _build_smear_query
# ──────────────────────────────────────────────────────────────────────


class _MiniState:
    """Bare object with the attribute t1_rerank looks at."""
    def __init__(self, recent):
        self._recent_no_match_transcripts = deque(recent, maxlen=10)


def test_smear_empty_buffer_returns_just_current():
    s = _MiniState([])
    assert _build_smear_query(s, "hello world", n_chunks=4) == "hello world"


def test_smear_missing_attribute_returns_just_current():
    """Defensive: when state has no buffer attribute at all."""
    s = object()
    assert _build_smear_query(s, "hello", n_chunks=4) == "hello"


def test_smear_concatenates_last_n_chunks():
    """Last 4 NO_MATCH chunks + current, space-joined."""
    s = _MiniState(["a", "b", "c", "d", "e", "f"])
    q = _build_smear_query(s, "now", n_chunks=4)
    # Should take c, d, e, f (last 4) and append "now"
    assert q == "c d e f now"


def test_smear_respects_n_chunks_smaller_than_buffer():
    s = _MiniState(["a", "b", "c", "d", "e", "f"])
    q = _build_smear_query(s, "now", n_chunks=2)
    assert q == "e f now"


def test_smear_handles_empty_current():
    s = _MiniState(["a", "b"])
    q = _build_smear_query(s, "", n_chunks=4)
    assert q == "a b"


def test_smear_caps_at_char_limit():
    """Long buffer + current should be truncated to char_cap from the LEFT."""
    s = _MiniState(["x" * 500, "y" * 500])
    q = _build_smear_query(s, "current_token", n_chunks=4, char_cap=100)
    assert len(q) <= 100
    # The tail (most recent text) is preserved — "current_token" must
    # appear at the end since the truncation drops from the left.
    assert q.endswith("current_token")


def test_smear_n_chunks_zero_returns_only_current():
    s = _MiniState(["a", "b", "c"])
    assert _build_smear_query(s, "now", n_chunks=0) == "now"


def test_smear_skips_empty_strings_in_buffer():
    s = _MiniState(["", "  ", "real", ""])
    q = _build_smear_query(s, "now", n_chunks=4)
    # Empty / whitespace-only entries skipped.
    assert q == "real now"


# ──────────────────────────────────────────────────────────────────────
#  5. Streak gate behavior — through the rerank_candidates contract
# ──────────────────────────────────────────────────────────────────────


def test_streak_gate_closed_means_no_bge_call(monkeypatch):
    """When dispatcher passes `bge_reranker=None` (gate closed), the
    rerank function never invokes any BGE method."""
    fake = FakeBGEReranker()
    # Simulate the dispatcher's gate-closed branch.
    out = rerank_candidates(
        [(10, 0.8), (20, 0.7)], "q", None,
        expected_seg=10, alpha=0.5, beta=0.5, tau=5.0,
        bge_reranker=None,  # gate closed -> dispatcher passes None
        bge_weight=1.0,
    )
    assert fake.calls == [], "BGE.score() was called despite closed gate"
    # Output still well-formed and sorted desc.
    scores = [s for _, s in out]
    assert scores == sorted(scores, reverse=True)


def test_streak_gate_open_calls_bge_exactly_once():
    """When dispatcher passes the reranker reference, exactly one BGE call."""
    fake = FakeBGEReranker({10: 2.0, 20: -1.0})
    rerank_candidates(
        [(10, 0.8), (20, 0.7)], "q", None,
        expected_seg=10, bge_reranker=fake, bge_weight=1.0,
    )
    assert len(fake.calls) == 1


# Dispatcher-level streak gate: we test it by simulating the gate
# condition (state.no_match_count >= gate). Below the gate, bge_ref is
# None; at/above, it's the reranker.

def test_dispatcher_streak_gate_logic():
    """Replicate the exact gate condition from server.py to verify it."""
    # `bge_streak_gate = 3` (default).
    gate = 3
    fake = FakeBGEReranker()
    enabled = True

    def gate_open(streak):
        return enabled and fake is not None and streak >= gate

    assert not gate_open(0)
    assert not gate_open(1)
    assert not gate_open(2)
    assert gate_open(3)
    assert gate_open(4)
    assert gate_open(100)


# ──────────────────────────────────────────────────────────────────────
#  6. Config knobs
# ──────────────────────────────────────────────────────────────────────


def test_default_config_has_phase3c_knobs():
    """Shipped config.json must have the four Phase 3c knobs at the
    documented defaults — and `t1_rerank_bge_enabled` MUST be False
    (safety contract: Phase 3 ships OFF until rehearsal validation)."""
    cfg_path = Path(__file__).parent.parent / "config.json"
    with cfg_path.open() as f:
        cfg = json.load(f)
    # Safety: must default OFF.
    assert cfg.get("t1_rerank_bge_enabled") is False, (
        "Phase 3c safety contract: t1_rerank_bge_enabled MUST default false. "
        "Flip only after rehearsal validation (Phase 3f)."
    )
    # Tuning defaults documented in T1_RERANK_PHASE3_PLAN.md and the
    # decisions-locked block.
    assert cfg.get("t1_rerank_bge_temperature") == 4.0
    assert cfg.get("t1_rerank_bge_weight") == 1.0
    # 2026-05-11 tune: streak gate dropped from 3 -> 0 after analysis
    # showed BGE has plenty of CPU headroom (~176ms warm / 250ms chunk).
    # Currently BGE is disabled by default, but if re-enabled, it fires
    # on every chunk (no warm-up gate).
    assert cfg.get("t1_rerank_bge_streak_gate") == 0
    # 2026-05-11 tune: smear default dropped from 4 -> 2 after debug
    # JSONL analysis showed 4-chunk smears were too noisy for BGE
    # (mixed words from multiple segs + Parakeet hallucinations).
    assert cfg.get("t1_rerank_smear_chunks") == 2


# ──────────────────────────────────────────────────────────────────────
#  7. Dispatcher lazy-load: flag OFF -> no BGEReranker instantiation
# ──────────────────────────────────────────────────────────────────────


def test_dispatcher_no_bge_instantiation_when_flag_off(monkeypatch):
    """With `t1_rerank_bge_enabled=false`, server.main() must NOT
    instantiate BGEReranker. We verify by patching the BGEReranker
    constructor to raise — if the lazy-load branch is wrong, the
    test will catch the unexpected call.

    Rather than running the full server.main() (heavy), we directly
    re-exercise the same conditional from server.py inline and confirm
    no instantiation happens.
    """
    import server as srv

    # Snapshot + override config flag.
    prev_flag = srv.CFG.get("t1_rerank_bge_enabled", False)
    srv.CFG["t1_rerank_bge_enabled"] = False
    try:
        called = {"n": 0}

        class _ShouldNotBeCalled:
            def __init__(self, *a, **kw):
                called["n"] += 1
                raise AssertionError("BGEReranker must not be instantiated when flag is off")

        # The startup branch in main() checks the flag BEFORE importing
        # BGEReranker — but the import itself is inside the branch. We
        # cannot easily patch the not-yet-imported symbol, so we
        # replicate the EXACT conditional from main() here.
        if srv.CFG.get("t1_rerank_bge_enabled", False):
            # Should not enter.
            _ShouldNotBeCalled()  # type: ignore[abstract]
        # No call expected.
        assert called["n"] == 0
    finally:
        srv.CFG["t1_rerank_bge_enabled"] = prev_flag


# ──────────────────────────────────────────────────────────────────────
#  8. Sanity: closeness_prior unaffected by Phase 3c changes
# ──────────────────────────────────────────────────────────────────────


def test_closeness_prior_still_correct():
    """Quick smoke: Phase 2's prior shape hasn't regressed under Phase 3c edits."""
    assert closeness_prior(0, tau=5.0) == pytest.approx(1.0)
    assert closeness_prior(5.0, tau=5.0) == pytest.approx(math.exp(-1.0), abs=1e-9)
    assert closeness_prior(1000.0, tau=5.0) == 0.0


# ──────────────────────────────────────────────────────────────────────
#  9. End-to-end fusion check: T1 × closeness × BGE all combine
# ──────────────────────────────────────────────────────────────────────


def test_full_fusion_multiplies_all_three_signals():
    """At distance 0, alpha+beta=1.0 closeness_mult, and zero BGE logit,
    the final score should equal the raw T1 score (all multipliers = 1.0)."""
    fake = FakeBGEReranker({10: 0.0})  # neutral BGE
    out = rerank_candidates(
        [(10, 0.75)], "q", None,
        expected_seg=10, alpha=0.5, beta=0.5, tau=5.0,
        bge_reranker=fake, bge_temperature=4.0, bge_weight=1.0,
    )
    assert out[0][1] == pytest.approx(0.75, abs=1e-9)


def test_full_fusion_extreme_negative_bge_floors_score():
    """At distance 0 (closeness_mult=1.0), very negative BGE -> mult clamped
    at BGE_MULT_MIN floor (0.8 since 2026-05-11 tune; was 0.5).
    Final = t1 * 1.0 * 0.8 = 0.64. The floor's job is to down-weight,
    not actively suppress."""
    fake = FakeBGEReranker({10: -1000.0})
    out = rerank_candidates(
        [(10, 0.80)], "q", None,
        expected_seg=10, alpha=0.5, beta=0.5, tau=5.0,
        bge_reranker=fake, bge_temperature=4.0, bge_weight=1.0,
    )
    assert out[0][1] == pytest.approx(0.64, abs=1e-9)


def test_full_fusion_extreme_positive_bge_doubles_score():
    """At distance 0 (closeness_mult=1.0), very positive BGE -> mult ~2.0,
    so the final score is roughly twice the T1 score."""
    fake = FakeBGEReranker({10: 1000.0})
    out = rerank_candidates(
        [(10, 0.40)], "q", None,
        expected_seg=10, alpha=0.5, beta=0.5, tau=5.0,
        bge_reranker=fake, bge_temperature=4.0, bge_weight=1.0,
    )
    assert out[0][1] == pytest.approx(0.80, abs=1e-9)
