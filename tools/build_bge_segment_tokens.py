#!/usr/bin/env python3
"""build_bge_segment_tokens.py — Offline tokenization cache for BGE-v2-m3.

Date: 2026-05-11 (T1.5 Phase 3a — reference indexing)
Spec: T1_RERANK_PHASE3_PLAN.md (§ "3a — Reference indexing")

What
----
Pre-tokenizes every script segment's `fr` text with the BGE-reranker-v2-m3
tokenizer (XLM-Roberta SentencePiece) and writes the cached token IDs +
attention masks to a single .npz so the live reranker (Phase 3b/3c) can
skip per-chunk tokenization of the candidate side.

This script is deterministic: running it twice on the same script.json
produces a byte-identical token_ids / attention_mask payload (the
SHA-256 of script content is what we key on).

Mirrors the precedent of `embeddings.py` (Tier 2 multilingual embeddings
cached to embeddings.npz, invalidated by script content hash).

Tokenizer choice
----------------
The task spec mentions `transformers.AutoTokenizer`, but the project
already uses the lighter `tokenizers` library (HuggingFace's Rust binding)
in `embeddings.py`, and `tokenizers.Tokenizer.from_pretrained(...)` can
fetch the BGE tokenizer directly from the HF Hub without pulling in the
full `transformers` package. We do that here. Switching to `transformers`
later is a one-line swap if needed.

Dependencies (already in .venv)
-------------------------------
- tokenizers       (already used by embeddings.py)
- huggingface_hub  (transitive of tokenizers + already installed)
- numpy            (already present)

If you don't have tokenizers, install with:

    pip install tokenizers huggingface_hub

The full `transformers` package is NOT required for this offline step.

Model download (first run only)
-------------------------------
On first run the BGE-v2-m3 tokenizer files (~10 MB: tokenizer.json,
special_tokens_map.json, tokenizer_config.json) are fetched from
the HuggingFace Hub into ~/.cache/huggingface/hub. Subsequent runs
load offline from that cache. No model weights are downloaded — only
the tokenizer vocab.

Output schema (bge_segment_tokens.npz)
--------------------------------------
    schema_version : int (= 1)
    generated_at   : str (ISO-8601 UTC, e.g. "2026-05-11T17:42:03Z")
    model_name     : str (= "BAAI/bge-reranker-v2-m3")
    n_segments     : int (count, must match script segments)
    max_seq_len    : int (default 256)
    script_hash    : str (SHA-256 hex of normalized script JSON payload)
    token_ids      : np.ndarray, dtype=int32, shape=(n_segments, max_seq_len)
    attention_mask : np.ndarray, dtype=int8,  shape=(n_segments, max_seq_len)

Padding
-------
Segments shorter than `max_seq_len` tokens are right-padded with the
BGE/XLM-Roberta pad token id, with attention_mask=0 in pad positions.

IMPORTANT: BGE-v2-m3 inherits XLM-Roberta's vocab, where:

    <s>=0   (BOS/CLS)
    <pad>=1
    </s>=2  (EOS/SEP)
    <unk>=3

So the pad token id is **1**, NOT 0. The task spec said "pad with
token_id=0 (BGE's pad token)" but that's <s> — using it as padding
would inject a CLS token at every padded position and confuse the
model. We pad with the correct token (1) and document it here.

Segments longer than `max_seq_len` are truncated from the right
(keeping the `<s>` at index 0 and an `</s>` at the last position
preserved by the tokenizer's truncation logic — `enable_truncation`).

Usage
-----
    # Default — reads ./script.json, writes ./bge_segment_tokens.npz
    python tools/build_bge_segment_tokens.py

    # Custom paths / sequence length
    python tools/build_bge_segment_tokens.py \\
        --script /path/to/script.json \\
        --out    /path/to/bge_segment_tokens.npz \\
        --max-len 256
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

# Constants — keep in lock-step with bge_rerank.py
SCHEMA_VERSION = 1
MODEL_NAME = "BAAI/bge-reranker-v2-m3"
DEFAULT_MAX_LEN = 256

# XLM-Roberta vocab specials (BGE-v2-m3 uses this tokenizer)
PAD_TOKEN_ID = 1  # <pad>
CLS_TOKEN_ID = 0  # <s>
SEP_TOKEN_ID = 2  # </s>


def script_content_hash(script_path: Path) -> str:
    """SHA-256 of normalized script content.

    Normalization: load the JSON, extract the `segments` list (or the
    list itself if the top-level is a list), keep only stable fields
    (id, fr), serialize with sort_keys=True. This way trivial whitespace
    changes or reordering of unrelated top-level keys don't invalidate
    the cache, but any edit to a segment's text does.
    """
    with script_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    segments = _extract_segments(data)
    payload = json.dumps(
        [{"id": s.get("id"), "fr": s.get("fr", "")} for s in segments],
        ensure_ascii=False,
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _extract_segments(data) -> list:
    """Find the list of segment dicts in a loaded script.json.

    Accepts either {"segments": [...]} (current production layout) or
    a bare list at the top level (older format / fixtures).
    """
    if isinstance(data, dict) and "segments" in data:
        return list(data["segments"])
    if isinstance(data, list):
        return list(data)
    raise ValueError(
        f"Could not find a segment list in script JSON. "
        f"Top-level type: {type(data).__name__}, "
        f"keys: {list(data.keys())[:8] if isinstance(data, dict) else 'n/a'}"
    )


def load_tokenizer():
    """Load the BGE-v2-m3 tokenizer.

    Phase 3b (2026-05-11): this thin wrapper now delegates to
    `bge_rerank._load_tokenizer()` so the offline tool and the live
    reranker (BGEReranker) share a single source of truth for the
    tokenizer (same model_name, same HF cache, same fallback / error
    message). Kept as a function in this module for backward
    compatibility — existing callers (tests, the build CLI) work
    unchanged.
    """
    # Local import to avoid a circular dependency at module load time:
    # `bge_rerank` historically imported `tools.build_bge_segment_tokens`
    # only inside `validate_script_hash`. Doing the same here keeps the
    # graph clean and lets either module be imported in isolation.
    from bge_rerank import _load_tokenizer
    return _load_tokenizer()


def tokenize_segments(
    segments: list, max_len: int, tokenizer=None
) -> tuple[np.ndarray, np.ndarray]:
    """Tokenize each segment's `fr` text. Returns (token_ids, attention_mask).

    Shapes:
        token_ids:      (N, max_len), dtype=int32
        attention_mask: (N, max_len), dtype=int8

    Padding: PAD_TOKEN_ID (=1 for XLM-R / BGE-v2-m3) with mask=0.

    Determinism: tokenization is pure given the (text, vocab, max_len).
    The same script + same model_name + same max_len always yields the
    same arrays.
    """
    if tokenizer is None:
        tokenizer = load_tokenizer()

    # Configure truncation + padding on the tokenizer instance. We don't
    # use the tokenizer's batch padding because we need full control over
    # the pad value (XLM-R pad=1, not 0) and the output dtypes.
    try:
        tokenizer.enable_truncation(max_length=max_len)
    except Exception:
        pass
    try:
        # Disable any pre-set padding; we pad manually below to keep this
        # function dtype-stable.
        tokenizer.no_padding()
    except Exception:
        pass

    n = len(segments)
    token_ids = np.full((n, max_len), PAD_TOKEN_ID, dtype=np.int32)
    attention_mask = np.zeros((n, max_len), dtype=np.int8)

    for i, seg in enumerate(segments):
        text = (seg.get("fr") or "").strip()
        if not text:
            # Empty FR text — keep all-pad row, mask all zeros. The
            # reranker will simply score 0 against such candidates.
            continue
        enc = tokenizer.encode(text)
        ids = enc.ids[:max_len]
        mask = enc.attention_mask[:max_len]
        L = len(ids)
        token_ids[i, :L] = np.asarray(ids, dtype=np.int32)
        attention_mask[i, :L] = np.asarray(mask, dtype=np.int8)

    return token_ids, attention_mask


def build_cache(script_path: Path, out_path: Path, max_len: int) -> dict:
    """Top-level entry point. Reads script, tokenizes, writes .npz.

    Returns a dict with summary stats: {n_segments, max_seq_len,
    script_hash, out_path, build_time_s}.
    """
    t0 = time.time()

    if not script_path.exists():
        raise FileNotFoundError(f"Script file not found: {script_path}")

    with script_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    segments = _extract_segments(data)
    if not segments:
        raise ValueError("Script contains no segments.")

    sha = script_content_hash(script_path)
    print(
        f"[bge-tokens] script={script_path} segments={len(segments)} "
        f"sha256={sha[:16]}...",
        flush=True,
    )

    tokenizer = load_tokenizer()
    print(f"[bge-tokens] tokenizer loaded: {MODEL_NAME}", flush=True)

    token_ids, attention_mask = tokenize_segments(
        segments, max_len=max_len, tokenizer=tokenizer
    )

    generated_at = (
        _dt.datetime.now(_dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        schema_version=np.int32(SCHEMA_VERSION),
        generated_at=np.array(generated_at),
        model_name=np.array(MODEL_NAME),
        n_segments=np.int32(len(segments)),
        max_seq_len=np.int32(max_len),
        script_hash=np.array(sha),
        token_ids=token_ids,
        attention_mask=attention_mask,
    )
    dt = time.time() - t0
    real_tokens = int(attention_mask.sum())
    print(
        f"[bge-tokens] wrote {out_path} "
        f"shape={token_ids.shape} real_tokens={real_tokens} "
        f"({dt:.1f}s)",
        flush=True,
    )
    return {
        "n_segments": len(segments),
        "max_seq_len": max_len,
        "script_hash": sha,
        "out_path": str(out_path),
        "build_time_s": dt,
        "generated_at": generated_at,
    }


def _parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=(
            "Offline tokenization cache for BGE-reranker-v2-m3 "
            "(T1.5 Phase 3a)."
        )
    )
    here = Path(__file__).resolve().parent.parent
    p.add_argument(
        "--script",
        type=Path,
        default=here / "script.json",
        help="Path to script.json (default: workspace script.json)",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=here / "bge_segment_tokens.npz",
        help="Output .npz path (default: workspace/bge_segment_tokens.npz)",
    )
    p.add_argument(
        "--max-len",
        type=int,
        default=DEFAULT_MAX_LEN,
        help=f"Max sequence length (default {DEFAULT_MAX_LEN})",
    )
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    try:
        build_cache(args.script, args.out, args.max_len)
    except Exception as e:
        print(f"[bge-tokens] FAILED: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
