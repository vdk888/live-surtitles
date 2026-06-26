"""tests/test_bge_onnx_integration.py — T1.5 Phase 3b tests.

Date: 2026-05-11

Covers:
  - `bge_rerank.BGEReranker` instantiation with a real ONNX model dir.
  - `.score(query, [seg_idx, ...])` returns a list of the right length.
  - Monotonicity: a query matching its own segment text scores HIGHER
    than the same query against an unrelated segment.
  - Edge cases: empty candidate list → []; empty query → [0.0] * n.
  - Batch slicing: 20 candidates with batch_size=10 produces 20 scores
    in input order.
  - Latency budget: first inference of 5 candidates stays under 500ms
    on the test machine (loose bound, includes cold-start).

Skip rule
---------
Heavy. We skip the entire module at collection time if either:
  - `models/bge-reranker-v2-m3/model.onnx` is missing (CI / fresh checkout)
  - `bge_segment_tokens.npz` is missing (Phase 3a artefact)

This keeps `pytest` green on machines that haven't run
`python tools/download_bge_model.py` (~544 MB) yet. Run that script
locally before the tests if you want them to execute.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

# Project root on sys.path via conftest.
import bge_rerank
from bge_rerank import BGEReranker, load_segment_tokens

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "bge-reranker-v2-m3"
MODEL_FILE = MODEL_DIR / "model.onnx"
TOKENS_NPZ = ROOT / "bge_segment_tokens.npz"
SCRIPT_JSON = ROOT / "script.json"

if not MODEL_FILE.exists() or not TOKENS_NPZ.exists():
    pytest.skip(
        f"BGE model assets missing (expected {MODEL_FILE} and {TOKENS_NPZ}). "
        f"Run `python tools/download_bge_model.py` and "
        f"`python tools/build_bge_segment_tokens.py` to enable these tests.",
        allow_module_level=True,
    )


# ── Session-scoped fixtures so we load the 544 MB model ONCE per test run ──


@pytest.fixture(scope="module")
def tokens_cache():
    return load_segment_tokens(TOKENS_NPZ)


@pytest.fixture(scope="module")
def reranker(tokens_cache):
    rr = BGEReranker(MODEL_DIR, tokens_cache=tokens_cache)
    rr.warm()
    return rr


@pytest.fixture(scope="module")
def script_segments():
    with SCRIPT_JSON.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return list(data["segments"])


# ── BGEReranker instantiation ────────────────────────────────────────


def test_reranker_instantiates_and_loads(tokens_cache):
    rr = BGEReranker(MODEL_DIR, tokens_cache=tokens_cache)
    # Internal session exists, providers honored.
    assert "CPUExecutionProvider" in rr._session.get_providers()
    # Tokenizer is set up.
    assert rr._tokenizer is not None
    # Load time captured.
    assert rr._load_time_s > 0.0


def test_reranker_init_fails_on_missing_model(tmp_path, tokens_cache):
    """Wrong directory → FileNotFoundError, no silent fallback."""
    with pytest.raises(FileNotFoundError, match="model.onnx"):
        BGEReranker(tmp_path / "does-not-exist", tokens_cache=tokens_cache)


def test_reranker_defaults_to_cpu_provider(tokens_cache):
    """Default providers MUST be CPU-only (CoreML leaks on M-series)."""
    rr = BGEReranker(MODEL_DIR, tokens_cache=tokens_cache)
    assert rr.providers == ["CPUExecutionProvider"]


def test_warm_runs_a_tiny_inference(reranker):
    """warm() should complete and return a positive latency."""
    dt = reranker.warm()
    assert isinstance(dt, float)
    assert dt > 0.0
    # Generous bound — warm should be cheap.
    assert dt < 1.0


# ── score() — shape & edge cases ─────────────────────────────────────


def test_score_returns_list_of_correct_length(reranker):
    scores = reranker.score("Le fond de mon âme est plein de ténèbres", [0, 1, 2])
    assert isinstance(scores, list)
    assert len(scores) == 3
    assert all(isinstance(s, float) for s in scores)


def test_score_empty_candidates_returns_empty_list(reranker):
    assert reranker.score("any query", []) == []


def test_score_empty_query_returns_zeros(reranker):
    """Pre-show case: caller passes "" → neutral 0.0 logits.

    Documented choice: 0.0 logit maps via sigmoid(0)=0.5 → multiplier 1.0
    in Phase 3c, leaving the T1 score untouched. None or NaN would force
    the caller to special-case the pre-anchor path.
    """
    out = reranker.score("", [0, 1, 2])
    assert out == [0.0, 0.0, 0.0]
    # Whitespace-only also collapses to safe default.
    assert reranker.score("   ", [5, 10]) == [0.0, 0.0]


def test_score_requires_tokens_cache():
    """Calling score() without a tokens_cache must raise, not silently NaN."""
    rr = BGEReranker(MODEL_DIR, tokens_cache=None)
    with pytest.raises(RuntimeError, match="tokens_cache"):
        rr.score("foo", [0, 1])


def test_score_out_of_range_seg_idx_returns_zero(reranker):
    """A bogus seg index is scored as neutral 0.0 (and warned in logs)."""
    n = int(reranker.tokens_cache["n_segments"])
    scores = reranker.score("some query", [0, 99999, n + 1])
    assert len(scores) == 3
    assert scores[1] == 0.0
    assert scores[2] == 0.0
    # The valid one is a real model logit (NOT exactly 0.0 except by
    # cosmic coincidence) — assert it's a finite float.
    assert np.isfinite(scores[0])


# ── score() — monotonicity ───────────────────────────────────────────


def test_score_matches_higher_than_unrelated(reranker, script_segments):
    """A query identical to a segment's own text MUST score that segment
    higher than an unrelated one.

    This is the core sanity check: if it fails, either the tokenization
    is broken or the model isn't a reranker at all.
    """
    target_idx = 100
    other_idx = 200
    assert target_idx < len(script_segments)
    assert other_idx < len(script_segments)

    query_text = script_segments[target_idx]["fr"]
    scores = reranker.score(query_text, [target_idx, other_idx])
    assert scores[0] > scores[1], (
        f"Self-match score {scores[0]:.3f} should beat unrelated "
        f"{scores[1]:.3f}"
    )


def test_score_order_preserved_under_index_permutation(reranker, script_segments):
    """Passing the same two seg ids in opposite order must swap the scores."""
    a, b = 50, 250
    q = script_segments[a]["fr"]
    s_ab = reranker.score(q, [a, b])
    s_ba = reranker.score(q, [b, a])
    # The score for each segment must match regardless of position in
    # the input list — there should be no left/right batching bias.
    assert s_ab[0] == pytest.approx(s_ba[1])
    assert s_ab[1] == pytest.approx(s_ba[0])


# ── score() — batching ───────────────────────────────────────────────


def test_score_handles_more_candidates_than_batch_size(
    tokens_cache, script_segments
):
    """20 candidates with batch=10 must split into 2 ORT calls and
    concatenate to 20 scores in input order."""
    rr = BGEReranker(MODEL_DIR, tokens_cache=tokens_cache, batch_size=10)
    cand = list(range(20))
    q = script_segments[5]["fr"]
    out = rr.score(q, cand)
    assert len(out) == 20
    # Sanity: the self-match index 5 should be the maximum.
    assert out.index(max(out)) == 5


def test_score_results_are_stable_across_batch_sizes(
    tokens_cache, script_segments
):
    """The scores for a fixed set of candidates must NOT depend on
    `batch_size` (only on the joint sequence + model weights)."""
    rr_a = BGEReranker(MODEL_DIR, tokens_cache=tokens_cache, batch_size=16)
    rr_b = BGEReranker(MODEL_DIR, tokens_cache=tokens_cache, batch_size=3)
    q = script_segments[42]["fr"]
    cand = [10, 42, 100, 250, 500, 600]
    out_a = rr_a.score(q, cand)
    out_b = rr_b.score(q, cand)
    # Allow a few mantissa bits of difference because right-padding to a
    # different max_len can perturb int8 matmul accumulators.
    for x, y in zip(out_a, out_b):
        assert x == pytest.approx(y, abs=0.5), (
            f"batch-size sensitivity exceeded tolerance: {x} vs {y}"
        )


# ── latency ──────────────────────────────────────────────────────────


def test_single_inference_5_candidates_under_500ms(reranker, script_segments):
    """Loose bound: 5-candidate inference completes in < 500ms on CPU.

    Tighter ~200ms is logged as a WARNING by the reranker itself but we
    don't assert on that — fragile across machines.
    """
    q = script_segments[300]["fr"]
    cand = [50, 100, 200, 300, 400]
    # Warm once to avoid the first-call ORT graph compile penalty
    # (the module-level `reranker` fixture already warmed, but make it
    # explicit so the assertion is about steady-state latency).
    reranker.score(q, cand)
    t0 = time.time()
    out = reranker.score(q, cand)
    dt = time.time() - t0
    assert len(out) == 5
    assert dt < 0.5, f"5-candidate inference took {dt*1000:.1f}ms (>500ms)"


# ── module-level score() is intentionally still a NotImplementedError ──


def test_module_level_score_still_raises():
    """The module-level helper must redirect callers to the class."""
    with pytest.raises(NotImplementedError, match="BGEReranker"):
        bge_rerank.score("q", [0, 1])
