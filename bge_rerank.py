"""bge_rerank.py — BGE-v2-m3 cross-encoder reranker for T1.5 Phase 3.

Date: 2026-05-11 (Phase 3b — ONNX integration: BGEReranker class + scoring)
Spec: T1_RERANK_PHASE3_PLAN.md

Architecture (full Phase 3, for reference)
------------------------------------------
T1 `find_match_topk(k=5)` produces a short list of candidate segments
ranked by lexical similarity. Those candidates are then passed through
`rerank_candidates()` in `t1_rerank.py`, which (in Phase 3) will combine:

  1. T1 lexical score       (the existing raw score)
  2. Closeness prior        (Phase 2 — `t1_rerank.closeness_prior`)
  3. BGE cross-encoder score (Phase 3 — this module)

The cross-encoder takes (query, candidate_fr) **joint** pairs and outputs
a relevance logit that is robust to token-level noise (Parakeet ASR
artefacts in our case). 10-20 nDCG points better than lexical scorers
on multilingual benchmarks.

Phased rollout (within Phase 3)
-------------------------------
  3a  (THIS COMMIT, 2026-05-11) — Reference indexing offline:
        - `tools/build_bge_segment_tokens.py` pre-tokenizes all 628
          script segments and writes them to `bge_segment_tokens.npz`.
        - This module exposes `load_segment_tokens` + `validate_script_hash`
          so downstream code (3b/3c) can read the cache.
        - NO model inference yet. `score(...)` is a stub.

  3b  — ONNX integration: load the BGE-v2-m3 ONNX model (int8) on CPU,
        wire `score(query, candidate_seg_indices)` to do joint
        (query, segment) cross-encoder inference using the pre-tokenized
        candidate side.

  3c  — Wiring into `t1_rerank.rerank_candidates`: fuse T1 × closeness ×
        BGE multipliers behind `t1_rerank_bge_enabled` (default FALSE).

  3d  — Pre-show load + graceful degrade if model files missing.

  3e  — A/B validation on May 8 baseline replay.

  3f  — Production gate (rehearsal first, then live show).

Cache file schema (`bge_segment_tokens.npz`)
--------------------------------------------
Keys returned by `load_segment_tokens`:

    schema_version : int    (= 1; loader raises ValueError on mismatch)
    generated_at   : str    (ISO-8601 UTC build timestamp)
    model_name     : str    (= "BAAI/bge-reranker-v2-m3")
    n_segments     : int    (e.g. 628)
    max_seq_len    : int    (e.g. 256)
    script_hash    : str    (SHA-256 of normalized script content)
    token_ids      : np.ndarray int32 (n_segments, max_seq_len)
    attention_mask : np.ndarray int8  (n_segments, max_seq_len)

Padding uses the XLM-Roberta pad token id = 1 (NOT 0; 0 is <s>).
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

log = logging.getLogger("surtitles.bge_rerank")

# Must match constants in tools/build_bge_segment_tokens.py.
SCHEMA_VERSION = 1
MODEL_NAME = "BAAI/bge-reranker-v2-m3"

# XLM-Roberta vocab specials (BGE-v2-m3 inherits this tokenizer).
PAD_TOKEN_ID = 1   # <pad>
CLS_TOKEN_ID = 0   # <s>
SEP_TOKEN_ID = 2   # </s>

# Phase 3b — per-inference latency budget on CPU. Anything above this gets
# logged as a warning. 200ms is the threshold for "we're starting to eat
# Parakeet's chunk budget"; not fatal, just a contention signal.
LATENCY_WARN_MS = 200.0

# Phase 3b — default max query sub-sequence length (after the query is
# tokenised). 64 is enough for ~4 Parakeet chunks of smeared transcript;
# the candidate side is capped by the offline cache's max_seq_len (256).
DEFAULT_QUERY_MAX_LEN = 64


def _load_tokenizer():
    """Load the BGE-v2-m3 tokenizer via `tokenizers.Tokenizer.from_pretrained`.

    Phase 3b — extracted from `tools/build_bge_segment_tokens.py` so the
    live reranker and the offline builder share one source of truth for
    the tokeniser (same model_name, same fallback / error message).

    Returns a `tokenizers.Tokenizer` instance with truncation enabled at
    `DEFAULT_QUERY_MAX_LEN` and any built-in padding disabled (we manage
    padding manually downstream to control the pad token id — XLM-R uses
    pad=1, NOT 0, see module-level comment).

    Raises:
        RuntimeError — if the `tokenizers` package is missing OR the HF
        Hub fetch fails (network / cache miss on first run).
    """
    try:
        from tokenizers import Tokenizer
    except ImportError as e:
        raise RuntimeError(
            "The `tokenizers` package is required. Install with:\n"
            "    pip install tokenizers huggingface_hub\n"
            f"(original error: {e})"
        )
    try:
        tok = Tokenizer.from_pretrained(MODEL_NAME)
    except Exception as e:  # noqa: BLE001 — network / hub failures
        raise RuntimeError(
            f"Failed to load {MODEL_NAME} tokenizer from HuggingFace Hub.\n"
            f"First run requires network access to fetch tokenizer.json (~10 MB).\n"
            f"Subsequent runs read from ~/.cache/huggingface/hub.\n"
            f"(original error: {type(e).__name__}: {e})"
        )

    # Configure truncation; turn off any pre-set padding (we manage it).
    try:
        tok.enable_truncation(max_length=DEFAULT_QUERY_MAX_LEN)
    except Exception:  # noqa: BLE001
        pass
    try:
        tok.no_padding()
    except Exception:  # noqa: BLE001
        pass
    return tok


def _scalar(value):
    """Extract a 0-dim numpy array to a plain Python scalar.

    np.load arrays come back wrapped — this normalizes them to int/str/etc.
    """
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            value = value.item()
        else:
            value = value.tolist()
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return value


def load_segment_tokens(path: Path | str) -> dict:
    """Load a BGE segment-token cache produced by build_bge_segment_tokens.py.

    Returns a dict with keys matching the .npz schema. Raises:

        FileNotFoundError — if `path` doesn't exist.
        ValueError        — if `schema_version` differs from SCHEMA_VERSION,
                            or if required keys / shapes are missing.

    Shape / dtype invariants enforced:
        token_ids:      int32, shape (n_segments, max_seq_len)
        attention_mask: int8,  shape (n_segments, max_seq_len)
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"BGE token cache not found: {p}")

    data = np.load(p, allow_pickle=False)
    keys = set(data.files)
    required = {
        "schema_version",
        "generated_at",
        "model_name",
        "n_segments",
        "max_seq_len",
        "script_hash",
        "token_ids",
        "attention_mask",
    }
    missing = required - keys
    if missing:
        raise ValueError(
            f"BGE token cache {p} is missing required keys: {sorted(missing)}"
        )

    schema_version = int(_scalar(data["schema_version"]))
    if schema_version != SCHEMA_VERSION:
        raise ValueError(
            f"BGE token cache schema_version={schema_version} "
            f"does not match expected {SCHEMA_VERSION}. "
            f"Rebuild with: python tools/build_bge_segment_tokens.py"
        )

    n_segments = int(_scalar(data["n_segments"]))
    max_seq_len = int(_scalar(data["max_seq_len"]))

    token_ids = data["token_ids"]
    attention_mask = data["attention_mask"]
    if token_ids.shape != (n_segments, max_seq_len):
        raise ValueError(
            f"BGE token cache token_ids shape {token_ids.shape} "
            f"!= ({n_segments}, {max_seq_len})"
        )
    if attention_mask.shape != (n_segments, max_seq_len):
        raise ValueError(
            f"BGE token cache attention_mask shape {attention_mask.shape} "
            f"!= ({n_segments}, {max_seq_len})"
        )
    if token_ids.dtype != np.int32:
        raise ValueError(
            f"BGE token cache token_ids dtype {token_ids.dtype} != int32"
        )
    if attention_mask.dtype != np.int8:
        raise ValueError(
            f"BGE token cache attention_mask dtype {attention_mask.dtype} "
            f"!= int8"
        )

    return {
        "schema_version": schema_version,
        "generated_at": _scalar(data["generated_at"]),
        "model_name": _scalar(data["model_name"]),
        "n_segments": n_segments,
        "max_seq_len": max_seq_len,
        "script_hash": _scalar(data["script_hash"]),
        "token_ids": token_ids,
        "attention_mask": attention_mask,
    }


def validate_script_hash(tokens_cache: dict, script_path: Path | str) -> bool:
    """Compare a freshly-computed hash of `script_path` to the cached hash.

    Returns True iff the script content hasn't changed since the cache
    was built. Returns False if the file is missing or unreadable
    (callers should treat that as "stale cache, rebuild").

    The hash is computed using the same normalization as
    `tools.build_bge_segment_tokens.script_content_hash` — we import that
    function to keep the canonical implementation in one place.
    """
    # Local import to keep this module dependency-light when only the
    # loader is needed. The tools/ module is on sys.path via the same
    # conftest pattern used by tests, and is also reachable at runtime
    # because it lives under the project root.
    try:
        # Prefer the canonical hasher from the build tool.
        from tools.build_bge_segment_tokens import script_content_hash
    except ImportError:
        # Fallback: inline the same algorithm.
        import hashlib
        import json

        def script_content_hash(path):
            with Path(path).open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and "segments" in data:
                segs = list(data["segments"])
            elif isinstance(data, list):
                segs = list(data)
            else:
                segs = []
            payload = json.dumps(
                [{"id": s.get("id"), "fr": s.get("fr", "")} for s in segs],
                ensure_ascii=False,
                sort_keys=True,
            ).encode("utf-8")
            return hashlib.sha256(payload).hexdigest()

    p = Path(script_path)
    if not p.exists():
        log.warning("validate_script_hash: %s not found — treating as stale.", p)
        return False
    try:
        live = script_content_hash(p)
    except Exception as e:
        log.warning("validate_script_hash: failed to hash %s (%s)", p, e)
        return False
    cached = str(tokens_cache.get("script_hash", ""))
    return live == cached


def score(
    query: str,
    candidate_seg_indices: Sequence[int],
    tokens_cache: Optional[dict] = None,
) -> list[float]:
    """Module-level `score()` is intentionally NOT implemented.

    Phase 3b moved scoring to the `BGEReranker` class because inference
    needs an ONNX session that must outlive the call. Calling this
    module-level function without instantiating a reranker first is
    almost certainly a bug — it would silently re-load 544 MB of weights
    every chunk. Raise loudly instead.

    Use:

        rr = BGEReranker(Path("models/bge-reranker-v2-m3"))
        rr.warm()                       # optional, one-time
        scores = rr.score(query, [seg_idx_0, seg_idx_1, ...])

    Phase 3c will instantiate this once per server boot and pass the
    reference into `t1_rerank.rerank_candidates`.
    """
    raise NotImplementedError(
        "bge_rerank.score is now BGEReranker.score (Phase 3b). "
        "Instantiate BGEReranker(model_dir=Path('models/bge-reranker-v2-m3')) "
        "and call .score(query, candidate_seg_indices) on it."
    )


# ──────────────────────────────────────────────────────────────────────
#  BGEReranker (Phase 3b)
# ──────────────────────────────────────────────────────────────────────


class BGEReranker:
    """Cross-encoder reranker around BGE-reranker-v2-m3 ONNX (int8).

    Lifecycle: instantiate ONCE per process at server boot (loading the
    model takes ~0.5-2s and ~600 MB RAM), then call `.score()` repeatedly
    on the hot path. The class holds:

      - the ORT InferenceSession (forced to CPU; CoreML leaks on M-series)
      - a shared tokenizer for the query side
      - an optional pre-tokenised candidate cache produced by
        `tools/build_bge_segment_tokens.py` (the "segment-side" tokens)

    Pad token id is 1 (XLM-R `<pad>`). The class concatenates query and
    candidate tokens as:

        [<s>] query_ids [</s> </s>] candidate_ids [</s>]   # length-capped

    matching the BGE-reranker training format. Token type ids are NOT
    fed to the model (config says `type_vocab_size=1`).

    Args:
        model_dir: directory containing `model.onnx` + `tokenizer.json`.
        tokens_cache: optional dict from `load_segment_tokens(...)`. If
            given, candidate-side tokenization is skipped on the hot
            path. If None, the caller can't call `.score()` with seg
            indices (would raise). Phase 3c wires this through.
        providers: ORT execution providers. Default
            `["CPUExecutionProvider"]`. **Do not pass CoreML** — the
            BGE-v2-m3 ONNX has the same memory leak the Parakeet model
            has on M-series Macs.
        batch_size: max number of candidates inferred in a single ORT
            call. We slice and concatenate above this. Default 16; the
            typical T1.5 candidate count is 5-10, so a single batch.
        max_total_len: per-pair sequence cap (query + sep + candidate +
            specials). Default 384, well below the model's 8194
            max_position_embeddings but big enough to keep our 64-token
            query + 256-token segment combos. Decreasing this lowers
            latency.
    """

    def __init__(
        self,
        model_dir: Path | str,
        tokens_cache: Optional[dict] = None,
        providers: Optional[Sequence[str]] = None,
        batch_size: int = 16,
        max_total_len: int = 384,
        query_max_len: int = DEFAULT_QUERY_MAX_LEN,
    ):
        self.model_dir = Path(model_dir)
        self.tokens_cache = tokens_cache
        self.batch_size = int(batch_size)
        self.max_total_len = int(max_total_len)
        self.query_max_len = int(query_max_len)

        # Default providers: CPU only. We do NOT honour an env override
        # silently — the caller must opt into anything other than CPU
        # by passing `providers=["CoreMLExecutionProvider", ...]`
        # explicitly. The default protects against accidental CoreML use.
        if providers is None:
            providers = ["CPUExecutionProvider"]
        self.providers = list(providers)

        model_path = self.model_dir / "model.onnx"
        if not model_path.exists():
            raise FileNotFoundError(
                f"BGE model not found at {model_path}. Run "
                f"`python tools/download_bge_model.py` first."
            )

        try:
            import onnxruntime as ort
        except ImportError as e:
            raise RuntimeError(
                f"onnxruntime is required: {e}"
            )

        t0 = time.time()
        # Single-thread is intentional: we share the CPU with Parakeet's
        # streaming inference, so giving ORT all cores would starve the
        # ASR pipeline. Phase 3c can revisit if profiling shows headroom.
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=so,
            providers=self.providers,
        )
        self._load_time_s = time.time() - t0
        log.info(
            "BGEReranker loaded model_dir=%s in %.2fs providers=%s",
            self.model_dir,
            self._load_time_s,
            self._session.get_providers(),
        )

        # Tokenizer for the query side. Prefer the local tokenizer.json
        # shipped alongside the model (no HF round-trip needed) to keep
        # offline operation fast; fall back to the canonical loader.
        self._tokenizer = self._load_local_tokenizer_or_fallback()

    def _load_local_tokenizer_or_fallback(self):
        """Load tokenizer.json from `self.model_dir` if present, else HF."""
        local_path = self.model_dir / "tokenizer.json"
        if local_path.exists():
            try:
                from tokenizers import Tokenizer
                tok = Tokenizer.from_file(str(local_path))
                try:
                    tok.enable_truncation(max_length=self.query_max_len)
                except Exception:  # noqa: BLE001
                    pass
                try:
                    tok.no_padding()
                except Exception:  # noqa: BLE001
                    pass
                return tok
            except Exception as e:  # noqa: BLE001
                log.warning(
                    "BGEReranker: local tokenizer load failed (%s); "
                    "falling back to HF Hub.",
                    e,
                )
        return _load_tokenizer()

    # ── public API ───────────────────────────────────────────────────

    def warm(self) -> float:
        """Run a tiny inference once to warm CPU caches / dispatch graph.

        Returns the warm-up latency in seconds. Use at server boot before
        the first real chunk arrives. Safe to call multiple times; each
        call is independent.
        """
        # 1 pair, very short — under 50ms on M-series CPU.
        ids = np.asarray(
            [[CLS_TOKEN_ID, SEP_TOKEN_ID]], dtype=np.int64
        )
        mask = np.ones_like(ids, dtype=np.int64)
        t0 = time.time()
        self._session.run(
            None, {"input_ids": ids, "attention_mask": mask}
        )
        dt = time.time() - t0
        log.info("BGEReranker.warm() ran in %.1fms", dt * 1000.0)
        return dt

    def score(
        self,
        query: str,
        candidate_seg_indices: Sequence[int],
    ) -> list[float]:
        """Cross-encoder logit scores for the given (query, candidate) pairs.

        Returns a list of `float` of length `len(candidate_seg_indices)`,
        in input order. The caller bounds these logits into a multiplier
        (Phase 3c).

        Edge cases:

          - `candidate_seg_indices == []`  →  returns `[]`.
          - `query == ""`                  →  returns `[0.0] * n`. We
            chose 0.0 (a neutral logit) over None because the multiplier
            in Phase 3c is `clamp(2*sigmoid(score/temp), 0.5, 2.0)` and
            `sigmoid(0)=0.5`, so a zero logit naturally collapses the
            BGE multiplier to 1.0 (identity, leaves T1 score untouched).
            Pre-show / pre-anchor callers should pass `""`.
          - No tokens_cache available    →  raises RuntimeError. The
            integration in Phase 3c is required to wire it in.

        Performance notes:

          - Single inference is logged at WARNING if it exceeds
            `LATENCY_WARN_MS` (default 200ms). This is our CPU-contention
            canary against Parakeet streaming.
          - We batch up to `self.batch_size` candidates per ORT call and
            concatenate. Padding inside a batch uses PAD_TOKEN_ID=1.
        """
        n = len(candidate_seg_indices)
        if n == 0:
            return []
        if not query or not query.strip():
            # Documented safe default; see docstring.
            return [0.0] * n
        if self.tokens_cache is None:
            raise RuntimeError(
                "BGEReranker.score requires a tokens_cache. Pass "
                "`tokens_cache=load_segment_tokens(...)` to __init__."
            )

        # Tokenize query once.
        q_enc = self._tokenizer.encode(query.strip())
        q_ids = list(q_enc.ids)[: self.query_max_len]

        # Build (input_ids, attention_mask) for every candidate, then
        # batch and run.
        cand_ids_table = self.tokens_cache["token_ids"]
        cand_mask_table = self.tokens_cache["attention_mask"]
        n_segments = int(self.tokens_cache["n_segments"])

        pairs: list[tuple[np.ndarray, np.ndarray]] = []
        for seg_idx in candidate_seg_indices:
            si = int(seg_idx)
            if si < 0 or si >= n_segments:
                # Out-of-range segments are scored as neutral (0.0); we
                # don't want one stray index to abort the whole batch.
                log.warning(
                    "BGEReranker.score: seg_idx %d out of range [0,%d); "
                    "scoring as 0.0",
                    si,
                    n_segments,
                )
                pairs.append((np.zeros(0, dtype=np.int64),
                              np.zeros(0, dtype=np.int64)))
                continue
            ids, mask = self._build_pair(
                q_ids,
                cand_ids_table[si],
                cand_mask_table[si],
            )
            pairs.append((ids, mask))

        # Run in batches.
        all_scores: list[float] = []
        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start : start + self.batch_size]
            # Skip the rare all-empty case (only happens if every index
            # was out-of-range).
            non_empty = [(a, b) for a, b in batch if a.size > 0]
            if not non_empty:
                all_scores.extend([0.0] * len(batch))
                continue

            input_ids, attn_mask = self._pad_batch(non_empty)
            t0 = time.time()
            out = self._session.run(
                None,
                {
                    "input_ids": input_ids,
                    "attention_mask": attn_mask,
                },
            )
            dt = time.time() - t0
            if dt * 1000.0 > LATENCY_WARN_MS:
                log.warning(
                    "BGEReranker inference SLOW: %.1fms (batch=%d, "
                    "max_seq=%d). Possible CPU contention with Parakeet.",
                    dt * 1000.0,
                    len(non_empty),
                    input_ids.shape[1],
                )
            logits = np.asarray(out[0]).reshape(-1)

            # Stitch back into batch order (insert 0.0 for the empty slots).
            it = iter(logits.tolist())
            for a, _b in batch:
                if a.size == 0:
                    all_scores.append(0.0)
                else:
                    all_scores.append(float(next(it)))

        return all_scores

    # ── internals ────────────────────────────────────────────────────

    def _build_pair(
        self,
        q_ids: list[int],
        cand_ids_row: np.ndarray,
        cand_mask_row: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build the joint (query, candidate) token sequence.

        Layout (XLM-R style): `<s> q </s> </s> c </s>`.

        The candidate row is already padded to the cache's `max_seq_len`
        but its real-token count is `cand_mask_row.sum()`. We strip the
        leading `<s>` and trailing `</s>` from the candidate side (they
        were added by the tokenizer during the offline build) so the
        joint sequence has exactly one `<s>` at the front and one `</s>`
        at the end. We re-add the sandwich `</s> </s>` separator.
        """
        # Find real (non-pad) length of candidate.
        c_real_len = int(cand_mask_row.sum())
        c_ids = cand_ids_row[:c_real_len].tolist()

        # Strip leading <s> and trailing </s> from candidate if present.
        if c_ids and c_ids[0] == CLS_TOKEN_ID:
            c_ids = c_ids[1:]
        if c_ids and c_ids[-1] == SEP_TOKEN_ID:
            c_ids = c_ids[:-1]

        # Build joint: <s> q </s></s> c </s>
        joint = [CLS_TOKEN_ID] + q_ids + [SEP_TOKEN_ID, SEP_TOKEN_ID] \
            + c_ids + [SEP_TOKEN_ID]
        # Hard cap to model's effective budget — we keep the prefix
        # (query + separators) and truncate the candidate side from the
        # right. In practice this rarely fires because q is <=64 and
        # cand is <=256, leaving ~64 headroom under 384.
        if len(joint) > self.max_total_len:
            # Reserve last token for </s> sentinel.
            prefix = [CLS_TOKEN_ID] + q_ids + [SEP_TOKEN_ID, SEP_TOKEN_ID]
            room = self.max_total_len - len(prefix) - 1
            joint = prefix + c_ids[:max(0, room)] + [SEP_TOKEN_ID]

        ids = np.asarray(joint, dtype=np.int64)
        mask = np.ones_like(ids, dtype=np.int64)
        return ids, mask

    @staticmethod
    def _pad_batch(
        pairs: list[tuple[np.ndarray, np.ndarray]],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Stack variable-length (ids, mask) into right-padded int64 arrays."""
        max_len = max(p[0].shape[0] for p in pairs)
        bsz = len(pairs)
        input_ids = np.full(
            (bsz, max_len), PAD_TOKEN_ID, dtype=np.int64
        )
        attention_mask = np.zeros((bsz, max_len), dtype=np.int64)
        for i, (ids, mask) in enumerate(pairs):
            L = ids.shape[0]
            input_ids[i, :L] = ids
            attention_mask[i, :L] = mask
        return input_ids, attention_mask
