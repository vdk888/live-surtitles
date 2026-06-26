"""
Semantic-embedding Tier 2 matcher for Hugo Surtitles.

Uses paraphrase-multilingual-MiniLM-L12-v2 via onnxruntime for offline,
no-GPU semantic similarity. Complements the Tier 1 string matcher in
server.py for paraphrase recovery.

Architecture:
  - Model + tokenizer loaded once at server startup (lazy — first call)
  - All script segment embeddings precomputed and cached to disk
    as embeddings.npz (invalidated by script.json hash)
  - Tier 2 called from process_transcription ONLY when Tier 1 fails
    AND no_match_count >= TIER2_MIN_NO_MATCH_STREAK (paraphrase suspected)

Dependencies (pip):
  - onnxruntime (already used by Parakeet, no new dep)
  - tokenizers      (HF Rust tokenizer binding; ~5 MB, pure wheel, no torch)
  - numpy           (already present)

If either dependency is missing or the model files are absent, Tier 2
silently disables itself — server.py still runs on Tier 1 alone.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger("surtitles.tier2")

# ── Config (read defaults; server.py overrides from CFG) ─────────
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
MODEL_DIM = 384
MAX_SEQ_LENGTH = 128  # MiniLM max; longer strings are truncated

# Mutable at runtime — server.py can override from config.json
TIER2_THRESHOLD = 0.72
TIER2_MIN_NO_MATCH_STREAK = 3
# Short transcriptions make multilingual embeddings unreliable — cosine can
# hit 0.7+ on noise with only 3-4 tokens. Require at least this many non-trivial
# words before Tier 2 is allowed to fire. Below this, we return None silently.
TIER2_MIN_WORDS = 5
# Cap the forward jump distance Tier 2 can produce. A wider window is useful
# for paraphrases but catastrophic for short noise: "Vas-y on l'a" (4 words
# of out-of-script chatter) shouldn't be allowed to skip 14 segments forward
# just because the embedding model found an adjacent imperative verb phrase.
# 2026-05-11 Step 3 reform: default bumped 6→15 to match config baseline.
# Server overrides this from CFG["tier2_max_skip"] at boot via configure().
TIER2_MAX_SKIP = 15

# Runtime on/off switch controlled by the operator panel. When True,
# is_enabled() returns False even if the model + embeddings are loaded.
# Separate from "model missing" so the operator can toggle live without
# re-loading the ONNX session. Default False = matcher runs when ready.
_disabled_by_user = False

# ── Module state (lazy-loaded) ───────────────────────────────────
_session = None             # onnxruntime.InferenceSession
_tokenizer = None           # tokenizers.Tokenizer
_input_names: list[str] = []  # cached from session for speed
_segment_embeddings: Optional[np.ndarray] = None  # (N, 384) float32
_segment_ids: Optional[np.ndarray] = None         # (N,) int64 — segment IDs (positional index)


# ── Paths / hashing ──────────────────────────────────────────────
def _model_dir() -> Path:
    """Where we expect the ONNX model + tokenizer files to live."""
    return Path(__file__).parent / "models" / MODEL_NAME


def _embeddings_cache_path() -> Path:
    return Path(__file__).parent / "embeddings.npz"


def _script_hash(script_segments: list) -> str:
    """Hash the script so we invalidate the embeddings cache when script changes."""
    payload = json.dumps(
        [{"id": s.get("id"), "fr": s.get("fr", "")} for s in script_segments],
        ensure_ascii=False,
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


# ── Config override (called from server.main) ────────────────────
def configure(threshold: Optional[float] = None,
              min_no_match_streak: Optional[int] = None,
              max_skip: Optional[int] = None) -> None:
    """Override module-level thresholds from CFG. Safe to call any time.

    `max_skip` (added 2026-05-05): cap on forward jump distance Tier 2 is
    allowed to produce, in segments. Default 6. Operator may widen this
    via the operator panel if a multi-voice section is causing the matcher
    to fall behind faster than Tier 2 can rescue at default cap.
    """
    global TIER2_THRESHOLD, TIER2_MIN_NO_MATCH_STREAK, TIER2_MAX_SKIP
    if threshold is not None:
        TIER2_THRESHOLD = float(threshold)
    if min_no_match_streak is not None:
        TIER2_MIN_NO_MATCH_STREAK = int(min_no_match_streak)
    if max_skip is not None:
        TIER2_MAX_SKIP = int(max_skip)


# ── Model loading ────────────────────────────────────────────────
def load_model_once() -> bool:
    """
    Load the ONNX embedding model and tokenizer. Returns True on success,
    False on failure (then Tier 2 is disabled and server continues with
    Tier 1 only). Never raises — failure is silent-with-warning by design.

    Expected files:
      models/paraphrase-multilingual-MiniLM-L12-v2/model.onnx
      models/paraphrase-multilingual-MiniLM-L12-v2/tokenizer.json
    """
    global _session, _tokenizer, _input_names

    if _session is not None and _tokenizer is not None:
        return True  # already loaded

    mdir = _model_dir()
    onnx_path = mdir / "model.onnx"
    tok_path = mdir / "tokenizer.json"

    if not onnx_path.exists() or not tok_path.exists():
        log.warning(
            "Tier 2 model files missing at %s. Expected model.onnx + tokenizer.json. "
            "See MODELS_README.md for download instructions. Tier 2 disabled.",
            mdir,
        )
        return False

    try:
        import onnxruntime as ort
    except ImportError as e:
        log.warning("Tier 2: onnxruntime not importable (%s). Disabled.", e)
        return False

    try:
        from tokenizers import Tokenizer
    except ImportError as e:
        log.warning(
            "Tier 2: 'tokenizers' library not installed (%s). "
            "Install with: pip install tokenizers. Tier 2 disabled.", e)
        return False

    try:
        t0 = time.time()
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Single-threaded is fine for ~120ms sentence embeddings and avoids
        # contention with the Parakeet worker.
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        session = ort.InferenceSession(
            str(onnx_path),
            sess_opts,
            providers=["CPUExecutionProvider"],
        )
        tokenizer = Tokenizer.from_file(str(tok_path))
        # MiniLM tokenizers don't always carry padding config — set defaults.
        try:
            tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        except Exception:
            pass
        try:
            tokenizer.enable_truncation(max_length=MAX_SEQ_LENGTH)
        except Exception:
            pass

        _session = session
        _tokenizer = tokenizer
        _input_names = [i.name for i in session.get_inputs()]
        log.info(
            "Tier 2 model loaded in %.2fs (inputs=%s)",
            time.time() - t0, _input_names,
        )
        return True
    except Exception as e:
        log.warning("Tier 2: model load failed (%s). Disabled.", e)
        _session = None
        _tokenizer = None
        _input_names = []
        return False


# ── Inference ────────────────────────────────────────────────────
def _build_onnx_inputs(ids: np.ndarray, mask: np.ndarray) -> dict:
    """Map tokenized arrays to the ONNX input names the model exposes.

    Different exports use slightly different names:
      - input_ids / attention_mask / token_type_ids  (optimum/transformers default)
      - input / mask                                 (rare)
    We handle both and supply a zeroed token_type_ids if the model needs it.
    """
    feed: dict = {}
    for name in _input_names:
        low = name.lower()
        if "input_id" in low or low in ("input", "ids"):
            feed[name] = ids
        elif "attention" in low or "mask" in low:
            feed[name] = mask
        elif "token_type" in low or "segment" in low:
            feed[name] = np.zeros_like(ids)
    return feed


def _mean_pool(last_hidden: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mean-pool token vectors, weighted by attention mask."""
    # last_hidden: (B, T, D) ; mask: (B, T)
    m = mask.astype(np.float32)[..., None]  # (B, T, 1)
    summed = (last_hidden * m).sum(axis=1)  # (B, D)
    counts = np.clip(m.sum(axis=1), 1e-9, None)  # (B, 1)
    return summed / counts


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.clip(n, 1e-12, None)


def _encode(texts: list[str]) -> Optional[np.ndarray]:
    """Run tokenizer + ONNX for a batch. Returns (N, D) L2-normalized, or None."""
    if _session is None or _tokenizer is None:
        return None
    if not texts:
        return np.zeros((0, MODEL_DIM), dtype=np.float32)

    encs = _tokenizer.encode_batch(texts)
    max_len = max((len(e.ids) for e in encs), default=1)
    max_len = min(max_len, MAX_SEQ_LENGTH)

    ids = np.zeros((len(encs), max_len), dtype=np.int64)
    mask = np.zeros((len(encs), max_len), dtype=np.int64)
    for i, e in enumerate(encs):
        L = min(len(e.ids), max_len)
        ids[i, :L] = e.ids[:L]
        mask[i, :L] = e.attention_mask[:L]

    feed = _build_onnx_inputs(ids, mask)
    try:
        outputs = _session.run(None, feed)
    except Exception as e:
        log.warning("Tier 2 ONNX inference failed: %s", e)
        return None

    # Output[0] is typically last_hidden_state (B, T, D). Some exports
    # already return pooled (B, D); detect by rank.
    out0 = outputs[0]
    if out0.ndim == 3:
        pooled = _mean_pool(out0, mask)
    elif out0.ndim == 2 and out0.shape[-1] == MODEL_DIM:
        pooled = out0
    else:
        log.warning("Tier 2: unexpected output shape %s", out0.shape)
        return None

    return _l2_normalize(pooled.astype(np.float32))


def embed_text(text: str) -> Optional[np.ndarray]:
    """Embed a single string. Returns (384,) float32 L2-normalized, or None."""
    if _session is None:
        return None
    if not text or not text.strip():
        return None
    vec = _encode([text])
    if vec is None or vec.shape[0] == 0:
        return None
    return vec[0]


def embed_batch(texts: list[str]) -> Optional[np.ndarray]:
    """Embed N strings in one ONNX call. Returns (N, 384) L2-normalized, or None."""
    if _session is None:
        return None
    return _encode(texts)


# ── Segment precomputation ───────────────────────────────────────
def precompute_segment_embeddings(
    script_segments: list,
    force_rebuild: bool = False,
) -> bool:
    """
    Populate _segment_embeddings and _segment_ids. Uses disk cache
    (embeddings.npz) if available AND script hash matches. Otherwise rebuilds.

    script_segments: list of {"id": int, "fr": str, ...} dicts.
    Returns True on success, False on failure.
    """
    global _segment_embeddings, _segment_ids

    if not script_segments:
        log.warning("Tier 2: precompute called with empty segment list.")
        return False

    want_hash = _script_hash(script_segments)
    cache_path = _embeddings_cache_path()

    # Try cache first
    if not force_rebuild and cache_path.exists():
        try:
            data = np.load(cache_path, allow_pickle=False)
            stored_hash = str(data["hash"].item()) if "hash" in data.files else ""
            if stored_hash == want_hash and "embeddings" in data.files and "ids" in data.files:
                emb = data["embeddings"].astype(np.float32)
                ids = data["ids"].astype(np.int64)
                if emb.shape == (len(script_segments), MODEL_DIM) and ids.shape == (len(script_segments),):
                    _segment_embeddings = emb
                    _segment_ids = ids
                    log.info(
                        "Tier 2 embeddings: loaded from cache (%d segments, hash=%s)",
                        emb.shape[0], stored_hash,
                    )
                    return True
                else:
                    log.info("Tier 2 cache shape mismatch — rebuilding.")
            else:
                log.info("Tier 2 cache hash mismatch — rebuilding.")
        except Exception as e:
            log.warning("Tier 2: cache read failed (%s) — rebuilding.", e)

    # Rebuild
    if not load_model_once():
        return False

    texts = [s.get("fr", "") for s in script_segments]
    ids = np.array([int(s.get("id", i)) for i, s in enumerate(script_segments)], dtype=np.int64)

    t0 = time.time()
    # Batch in groups to keep peak memory small (sentences are short).
    BATCH = 64
    rows: list[np.ndarray] = []
    for i in range(0, len(texts), BATCH):
        chunk = texts[i:i + BATCH]
        vec = _encode(chunk)
        if vec is None:
            log.warning("Tier 2: embedding batch %d failed — aborting precompute.", i)
            return False
        rows.append(vec)
    emb = np.vstack(rows).astype(np.float32)
    log.info(
        "Tier 2 embeddings: computed %d segments in %.1fs",
        emb.shape[0], time.time() - t0,
    )

    _segment_embeddings = emb
    _segment_ids = ids

    # Save cache (best-effort)
    try:
        np.savez_compressed(
            cache_path,
            embeddings=emb,
            ids=ids,
            hash=np.array(want_hash),
        )
        log.info("Tier 2 embeddings cached to %s", cache_path)
    except Exception as e:
        log.warning("Tier 2: cache write failed (%s) — in-memory only.", e)

    return True


# ── Tier 2 match ─────────────────────────────────────────────────
def tier2_match(
    transcription: str,
    current_pos: int,
    total_segments: int,
    search_forward: int = 25,   # wider than Tier 1's 15
    search_backward: int = 5,   # wider than Tier 1's 3
    already_spoken: Optional[set] = None,
    max_skip_override: Optional[int] = None,
    threshold_override: Optional[float] = None,
) -> Optional[tuple[int, float]]:
    """
    Tier 2 semantic match. Returns (segment_index, similarity) if a segment
    scores above TIER2_THRESHOLD within the search window, else None.

    `already_spoken`: set of segment indices to exclude (same dedup as Tier 1).
    `current_pos` / `total_segments`: positional indices into state.segments.
    `max_skip_override`: optional per-call cap on forward skip (replaces the
      module-level TIER2_MAX_SKIP). Used by server.py to grow the cap
      segment-by-segment as the cascade deepens past the Tier 2 gate.
    `threshold_override`: optional per-call replacement for the module-level
      TIER2_THRESHOLD. Used by server.py's Change C (2026-05-08) so the
      caller can apply its own per-candidate distance ramp on top of a
      lower scan floor.
    """
    if _session is None or _segment_embeddings is None:
        return None
    if not transcription or not transcription.strip():
        return None
    if total_segments <= 0:
        return None

    # Short-transcription guard: multilingual embeddings are noisy on
    # <5-word inputs. Tier 1 already handles short inputs via prefix match;
    # Tier 2 should only try when there's enough content for a reliable
    # semantic signal.
    n_words = len(transcription.strip().split())
    if n_words < TIER2_MIN_WORDS:
        log.debug(
            "Tier 2 skipped: transcription too short (%d < %d words)",
            n_words, TIER2_MIN_WORDS,
        )
        return None

    q = embed_text(transcription)
    if q is None:
        return None

    start = max(0, current_pos - search_backward)
    end = min(total_segments, current_pos + search_forward)
    if start >= end:
        return None

    # Cosine = dot product on L2-normalized vectors.
    window = _segment_embeddings[start:end]          # (W, D)
    sims = window @ q.astype(np.float32)             # (W,)

    # Mask out already-spoken segments
    if already_spoken:
        for gi in already_spoken:
            if start <= gi < end:
                sims[gi - start] = -np.inf

    if not np.isfinite(sims).any():
        return None

    best_local = int(np.argmax(sims))
    best_sim = float(sims[best_local])
    effective_threshold = (threshold_override
                            if threshold_override is not None
                            else TIER2_THRESHOLD)
    if best_sim >= effective_threshold:
        best_global = start + best_local
        # Forward-skip cap: reject rescues that jump unrealistically far.
        # Short embeddings + wide window occasionally pick a distant segment
        # that shares an imperative-verb pattern ("vas-y" ~ "venez par ici").
        # For real paraphrase recovery, the actor is within a few lines of
        # current_pos; large jumps are more likely noise.
        # max_skip_override (2026-05-05): when set by server.py, replaces
        # the module-level TIER2_MAX_SKIP for THIS call only — used to
        # let Tier 2's reach grow segment-by-segment as the cascade
        # deepens past the Tier 2 gate.
        effective_max_skip = (max_skip_override
                              if max_skip_override is not None
                              else TIER2_MAX_SKIP)
        skip = best_global - current_pos
        if skip > effective_max_skip:
            log.info(
                "Tier 2 match rejected: skip=%d > MAX_SKIP=%d "
                "(seg_idx=%d, sim=%.2f) — suspected noise match",
                skip, effective_max_skip, best_global, best_sim,
            )
            return None
        return (best_global, best_sim)
    return None


def tier2_match_in_range(
    transcription: str,
    start_idx: int,
    end_idx: int,
    threshold: Optional[float] = None,
    already_spoken: Optional[set] = None,
) -> Optional[tuple[int, float]]:
    """Tier 3 / emergency-rescue scan: same semantic match as tier2_match,
    but with an explicit absolute [start_idx, end_idx) range — no notion
    of `current_pos`, no skip cap (the explicit range IS the bound),
    no short-transcription guard.

    Used by `server.try_emergency_rescue()` when the matcher is deeply
    stuck and we want to scan a window centered on the live-pace-derived
    expected_seg, regardless of how far that is from current_pos.

    Returns (segment_index, similarity) if any segment in the range scores
    ≥ threshold, else None. If multiple segments tie, picks the highest
    similarity (np.argmax).

    `threshold` defaults to module-level TIER2_THRESHOLD if None.
    `already_spoken`: same dedup contract as tier2_match.
    """
    if _session is None or _segment_embeddings is None:
        return None
    if not transcription or not transcription.strip():
        return None
    # Sanitize range against embeddings array bounds
    total = _segment_embeddings.shape[0]
    start = max(0, start_idx)
    end = min(total, end_idx)
    if start >= end:
        return None

    if threshold is None:
        threshold = TIER2_THRESHOLD

    q = embed_text(transcription)
    if q is None:
        return None

    window = _segment_embeddings[start:end]               # (W, D)
    sims = window @ q.astype(np.float32)                   # (W,)

    # Mask out already-spoken segments
    if already_spoken:
        for gi in already_spoken:
            if start <= gi < end:
                sims[gi - start] = -np.inf

    if not np.isfinite(sims).any():
        return None

    best_local = int(np.argmax(sims))
    best_sim = float(sims[best_local])
    if best_sim >= threshold:
        return (start + best_local, best_sim)
    return None


def set_enabled(on: bool) -> None:
    """Operator-panel toggle: turn Tier 2 on/off at runtime without unloading
    the model. Safe to call from any thread — only flips a module-level flag."""
    global _disabled_by_user
    _disabled_by_user = not bool(on)


def is_enabled() -> bool:
    """True if Tier 2 is ready to use (model + embeddings loaded) AND the
    operator hasn't disabled it at runtime via set_enabled(False)."""
    if _disabled_by_user:
        return False
    return _session is not None and _segment_embeddings is not None


def is_available() -> bool:
    """True if the model + embeddings are loaded, regardless of the runtime
    on/off flag. Used for UI state ('N/A' vs 'OFF' vs 'ACTIVE')."""
    return _session is not None and _segment_embeddings is not None
