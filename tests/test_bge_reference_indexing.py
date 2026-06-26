"""tests/test_bge_reference_indexing.py — T1.5 Phase 3a tests.

Date: 2026-05-11

Covers:
  - `bge_rerank.load_segment_tokens`: schema validation (keys, types,
    shapes) and schema_version mismatch error.
  - `bge_rerank.validate_script_hash`: matches when script unchanged,
    fails when script content edited.
  - `tools.build_bge_segment_tokens.build_cache`: idempotent (same
    inputs → identical token_ids / attention_mask).

The actual BGE tokenizer download is slow (~2-5s the first time, then
cached). We skip the whole suite if the tokenizer can't be loaded —
this happens in CI environments without HF Hub access. The skip
message names the missing dependency explicitly so the failure mode
is clear.

Tokenization runs only ONCE per session, on the mini 3-segment fixture.
The cache is generated in `setup_module` and reused by every test.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

# `conftest.py` puts the project root on sys.path.
import bge_rerank
from tools.build_bge_segment_tokens import (
    SCHEMA_VERSION,
    PAD_TOKEN_ID,
    build_cache,
    script_content_hash,
    tokenize_segments,
)


DATA_DIR = Path(__file__).parent / "data"
MINI_SCRIPT = DATA_DIR / "mini_script.json"
MINI_CACHE = DATA_DIR / "mini_bge_tokens.npz"
MINI_MAX_LEN = 32  # tiny — keep test artefact small

# Set when setup_module successfully tokenizes; tests skip otherwise.
_tokenizer_available = False
_skip_reason = ""


def setup_module(module):
    """Build the mini cache once per pytest session.

    If the BGE tokenizer cannot be loaded (no network, no HF cache),
    record the reason and let each test skip with a clear message
    rather than failing the whole suite.
    """
    global _tokenizer_available, _skip_reason
    if not MINI_SCRIPT.exists():
        _skip_reason = f"Mini fixture missing: {MINI_SCRIPT}"
        return

    # Wipe any stale cache from a previous run so we exercise the build
    # path freshly. Idempotency test re-creates on top of this.
    if MINI_CACHE.exists():
        MINI_CACHE.unlink()

    try:
        build_cache(MINI_SCRIPT, MINI_CACHE, max_len=MINI_MAX_LEN)
        _tokenizer_available = True
    except Exception as e:
        _skip_reason = (
            f"BGE tokenizer unavailable ({type(e).__name__}: {e}). "
            f"This is expected in offline / no-HF-hub environments. "
            f"Install `tokenizers` and ensure network access on first run."
        )


def teardown_module(module):
    """Best-effort cleanup so we don't litter tests/data/ with .npz."""
    if MINI_CACHE.exists():
        try:
            MINI_CACHE.unlink()
        except OSError:
            pass


def _require_tokenizer():
    if not _tokenizer_available:
        pytest.skip(_skip_reason or "BGE tokenizer unavailable")


# ── load_segment_tokens ──────────────────────────────────────────


def test_load_segment_tokens_schema_keys_types_and_shapes():
    """Every required key is present with the expected scalar/array type."""
    _require_tokenizer()
    cache = bge_rerank.load_segment_tokens(MINI_CACHE)

    # Required keys
    expected_keys = {
        "schema_version", "generated_at", "model_name",
        "n_segments", "max_seq_len", "script_hash",
        "token_ids", "attention_mask",
    }
    assert set(cache.keys()) == expected_keys

    # Scalars
    assert cache["schema_version"] == SCHEMA_VERSION
    assert cache["model_name"] == "BAAI/bge-reranker-v2-m3"
    assert cache["n_segments"] == 3       # fixture has 3 segments
    assert cache["max_seq_len"] == MINI_MAX_LEN
    assert isinstance(cache["script_hash"], str)
    assert len(cache["script_hash"]) == 64  # sha256 hex digest
    assert isinstance(cache["generated_at"], str)
    assert "T" in cache["generated_at"]    # ISO-8601 has a T separator

    # Arrays — dtype + shape
    tids = cache["token_ids"]
    mask = cache["attention_mask"]
    assert tids.dtype == np.int32
    assert mask.dtype == np.int8
    assert tids.shape == (3, MINI_MAX_LEN)
    assert mask.shape == (3, MINI_MAX_LEN)

    # Non-trivial content: every segment in the fixture has text, so
    # the first token should not be the pad token (it should be <s>=0
    # for XLM-Roberta).
    for i in range(3):
        assert tids[i, 0] != PAD_TOKEN_ID
        assert mask[i, 0] == 1

    # Padding integrity: where mask==0, token id should be PAD_TOKEN_ID.
    assert np.all(tids[mask == 0] == PAD_TOKEN_ID)


def test_load_segment_tokens_raises_on_schema_version_mismatch(tmp_path):
    """A cache file with a bumped schema_version should raise ValueError."""
    _require_tokenizer()
    # Build a forged cache with schema_version=999
    bogus = tmp_path / "bogus.npz"
    n, L = 2, 8
    np.savez_compressed(
        bogus,
        schema_version=np.int32(999),
        generated_at=np.array("2026-05-11T00:00:00Z"),
        model_name=np.array("BAAI/bge-reranker-v2-m3"),
        n_segments=np.int32(n),
        max_seq_len=np.int32(L),
        script_hash=np.array("0" * 64),
        token_ids=np.zeros((n, L), dtype=np.int32),
        attention_mask=np.zeros((n, L), dtype=np.int8),
    )
    with pytest.raises(ValueError, match="schema_version"):
        bge_rerank.load_segment_tokens(bogus)


def test_load_segment_tokens_raises_on_missing_key(tmp_path):
    """A cache file missing a required key should raise ValueError."""
    bogus = tmp_path / "partial.npz"
    # Omit `attention_mask`.
    np.savez_compressed(
        bogus,
        schema_version=np.int32(SCHEMA_VERSION),
        generated_at=np.array("2026-05-11T00:00:00Z"),
        model_name=np.array("BAAI/bge-reranker-v2-m3"),
        n_segments=np.int32(0),
        max_seq_len=np.int32(8),
        script_hash=np.array("0" * 64),
        token_ids=np.zeros((0, 8), dtype=np.int32),
    )
    with pytest.raises(ValueError, match="missing required keys"):
        bge_rerank.load_segment_tokens(bogus)


def test_load_segment_tokens_raises_when_file_missing(tmp_path):
    """A non-existent path should raise FileNotFoundError."""
    missing = tmp_path / "does_not_exist.npz"
    with pytest.raises(FileNotFoundError):
        bge_rerank.load_segment_tokens(missing)


# ── validate_script_hash ─────────────────────────────────────────


def test_validate_script_hash_matches_when_script_unchanged():
    """Freshly built cache must validate against its source script."""
    _require_tokenizer()
    cache = bge_rerank.load_segment_tokens(MINI_CACHE)
    assert bge_rerank.validate_script_hash(cache, MINI_SCRIPT) is True


def test_validate_script_hash_fails_when_script_content_changes(tmp_path):
    """Editing a segment's `fr` must invalidate the cache."""
    _require_tokenizer()
    cache = bge_rerank.load_segment_tokens(MINI_CACHE)

    # Write an edited copy of the mini script to a temp file.
    with MINI_SCRIPT.open("r", encoding="utf-8") as f:
        data = json.load(f)
    data["segments"][0]["fr"] = "Bonjour, j'ai changé le texte."
    edited = tmp_path / "edited_script.json"
    with edited.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)

    assert bge_rerank.validate_script_hash(cache, edited) is False


def test_validate_script_hash_returns_false_when_script_missing(tmp_path):
    """A vanished script file should be reported as stale (not crash)."""
    _require_tokenizer()
    cache = bge_rerank.load_segment_tokens(MINI_CACHE)
    assert bge_rerank.validate_script_hash(cache, tmp_path / "nope.json") is False


def test_script_content_hash_is_stable_and_ignores_unrelated_keys(tmp_path):
    """Adding a top-level key that isn't `segments` must not change the hash."""
    base = tmp_path / "a.json"
    with base.open("w", encoding="utf-8") as f:
        json.dump(
            {"segments": [{"id": 0, "fr": "Bonjour"}], "title": "X"},
            f,
            ensure_ascii=False,
        )
    h1 = script_content_hash(base)

    # Same segments, different unrelated top-level metadata.
    other = tmp_path / "b.json"
    with other.open("w", encoding="utf-8") as f:
        json.dump(
            {"segments": [{"id": 0, "fr": "Bonjour"}], "title": "Y",
             "author": "test"},
            f,
            ensure_ascii=False,
        )
    h2 = script_content_hash(other)
    assert h1 == h2

    # Edit the fr text — hash MUST change.
    edited = tmp_path / "c.json"
    with edited.open("w", encoding="utf-8") as f:
        json.dump(
            {"segments": [{"id": 0, "fr": "Bonjour!"}], "title": "X"},
            f,
            ensure_ascii=False,
        )
    h3 = script_content_hash(edited)
    assert h3 != h1


# ── build idempotency ────────────────────────────────────────────


def test_build_is_idempotent(tmp_path):
    """Two consecutive builds on the same script produce identical arrays."""
    _require_tokenizer()
    out_a = tmp_path / "a.npz"
    out_b = tmp_path / "b.npz"
    build_cache(MINI_SCRIPT, out_a, max_len=MINI_MAX_LEN)
    build_cache(MINI_SCRIPT, out_b, max_len=MINI_MAX_LEN)

    a = bge_rerank.load_segment_tokens(out_a)
    b = bge_rerank.load_segment_tokens(out_b)

    # token_ids / attention_mask MUST be byte-identical (tokenization is
    # deterministic; padding scheme is fixed; nothing time-dependent
    # in the arrays themselves).
    np.testing.assert_array_equal(a["token_ids"], b["token_ids"])
    np.testing.assert_array_equal(a["attention_mask"], b["attention_mask"])
    assert a["script_hash"] == b["script_hash"]
    assert a["n_segments"] == b["n_segments"] == 3
    assert a["max_seq_len"] == b["max_seq_len"] == MINI_MAX_LEN


def test_tokenize_segments_pads_and_truncates_correctly():
    """A long segment beyond max_len gets truncated; short ones are padded."""
    _require_tokenizer()
    from tools.build_bge_segment_tokens import load_tokenizer
    tok = load_tokenizer()
    segments = [
        {"id": 0, "fr": "Salut"},            # very short → mostly padding
        {"id": 1, "fr": "Bonjour " * 100},   # long → truncated
    ]
    ids, mask = tokenize_segments(segments, max_len=16, tokenizer=tok)

    assert ids.shape == (2, 16)
    assert mask.shape == (2, 16)
    # Short input has trailing padding.
    assert int(mask[0].sum()) < 16
    # Where mask==0, token must be the pad token.
    assert np.all(ids[0][mask[0] == 0] == PAD_TOKEN_ID)
    # Long input fills the whole window.
    assert int(mask[1].sum()) == 16


def test_score_stub_raises_not_implemented():
    """Phase 3b is not done — score() must fail loudly, not silently."""
    with pytest.raises(NotImplementedError):
        bge_rerank.score("any query", [0, 1, 2])
