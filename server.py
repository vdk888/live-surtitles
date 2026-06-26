#!/usr/bin/env python3
"""
Hugo Surtitles — Live French-to-English Theater Translation

Pipeline: streaming VAD, parallel inference, Parakeet TDT v3 (ONNX),
Tier 2 semantic matcher, stack-mode context lines.

Usage:
    python server.py                    # Start with default config
    python server.py --model small      # Use smaller model for testing
    python server.py --script script.json  # Specify script file
"""

__version__ = "5.7"

import asyncio
import datetime
import json
import statistics
import logging
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import uuid
import wave
from collections import deque
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Optional

import aiohttp
from aiohttp import web
import numpy as np
try:
    import sounddevice as sd
    HAS_SOUNDDEVICE = True
except (OSError, ImportError) as _sd_err:
    sd = None
    HAS_SOUNDDEVICE = False
    _SD_IMPORT_ERROR = f"{type(_sd_err).__name__}: {_sd_err}"
    # Log the actual error for debugging ARM64 Windows sounddevice issues.
    # (We can't use our logger yet — it's not initialized at import time.)
    print(f"[sounddevice import failed: {_SD_IMPORT_ERROR}]", flush=True)

# Block torchaudio from loading (causes DLL errors on some Windows setups)
import sys
sys.modules['torchaudio'] = type(sys)('torchaudio')
sys.modules['torchaudio'].__version__ = '0.0.0'

# torch is optional: only Silero VAD needs it. Production uses Parakeet (ONNX)
# for ASR and energy-based VAD, so torch is a ~1 GB dep we can avoid installing.
try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False

# Tier 2 semantic matcher (optional — imports gracefully, disables itself if deps missing)
try:
    import embeddings as emb_tier2
    HAS_TIER2 = True
except ImportError:
    HAS_TIER2 = False
    emb_tier2 = None

# Try backends in order: Parakeet (fastest CPU) → MLX Whisper (Mac GPU) → faster-whisper (CPU fallback)
HAS_PARAKEET = False
HAS_MLX = False

try:
    import onnx_asr
    HAS_PARAKEET = True
    log_backend = "Parakeet TDT v3 (ONNX, ~10x faster than Whisper)"
except ImportError:
    try:
        import mlx_whisper
        HAS_MLX = True
        log_backend = "MLX Whisper (Apple Silicon Metal GPU)"
    except ImportError:
        from faster_whisper import WhisperModel
        log_backend = "faster-whisper (CPU)"

# ── Logging ──────────────────────────────────────────────────────
# Tee logs to BOTH stdout (so the operator sees them in the cmd window) and
# a rotating file. The log file MUST live outside the project dir if the
# project is inside OneDrive — otherwise OneDrive sync triggers on every log
# write, causing Chrome to refresh the operator/display tabs and reset state.
# We use the OS temp dir (%TEMP% on Windows) which OneDrive never touches.
_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(message)s"
_LOG_DATEFMT = "%H:%M:%S"
import tempfile as _tempfile
_log_dir = Path(_tempfile.gettempdir()) / "live-surtitles"
try:
    _log_dir.mkdir(parents=True, exist_ok=True)
    _log_path = _log_dir / "server.log"
except Exception:
    _log_path = Path(__file__).parent / "server.log"  # fallback: project dir
try:
    from logging.handlers import RotatingFileHandler
    _file_handler = RotatingFileHandler(_log_path, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    _file_handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATEFMT))
    _stream_handler = logging.StreamHandler()
    _stream_handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATEFMT))
    logging.basicConfig(level=logging.INFO, handlers=[_stream_handler, _file_handler])
except Exception:
    # Fallback to plain stdout if file handler fails
    logging.basicConfig(level=logging.INFO, format=_LOG_FORMAT, datefmt=_LOG_DATEFMT)
log = logging.getLogger("surtitles")
log.info(f"Log file: {_log_path}")

# Silence the asyncio ConnectionResetError spam Windows produces when a browser
# tab closes its WebSocket abruptly. The error itself is harmless cleanup noise
# from _ProactorBasePipeTransport — we install a custom asyncio exception
# handler that swallows ONLY these specific exceptions, letting everything else
# log normally.
def _quiet_asyncio_handler(loop, context):
    exc = context.get("exception")
    if isinstance(exc, ConnectionResetError):
        return  # ignore — abrupt WS close on Windows is normal
    # Default handling for everything else
    loop.default_exception_handler(context)

# ── Config ───────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent

def load_config():
    with open(BASE_DIR / "config.json", encoding="utf-8") as f:
        return json.load(f)

CFG = load_config()

# Settings that should be persisted to config.json when changed via the operator
# panel — this is the runtime → disk loop so user-tuned defaults survive restart.
# We list keys explicitly (allowlist) to avoid accidentally writing internal/
# computed state to disk. The 'scenes' array and infrastructure keys (port,
# sample_rate, etc.) are NEVER written — they're authored by hand.
PERSISTED_KEYS = {
    "match_threshold", "min_speech_s", "energy_threshold", "vad_threshold",
    "fade_delay_s", "fade_duration_s",
    "min_display_s", "context_lines_count",
    "font_scale", "text_x", "text_y", "text_width",
    "font_family", "font_weight", "font_italic",
    "anim_typewriter", "anim_speed_ms",
    "sliding_window_enabled", "sliding_window_s", "sliding_hop_s",
    "tier2_enabled", "tier2_threshold", "tier2_min_no_match_streak",
    # Step 1 (2026-05-05): match-window + Tier 2 leap caps were hardcoded
    # constants that operator could not adjust. Now exposed as CFG keys so
    # the operator panel can tune them mid-show. Defaults match the prior
    # hardcoded values, so behavior is identical when the operator doesn't
    # touch the new sliders.
    "match_window_forward", "match_window_backward", "tier2_max_skip",
}

def save_config():
    """Persist CFG back to config.json atomically.

    Atomic write: write to a temp file then os.replace() onto the real config.
    Avoids corruption if the process is killed mid-write (shows on Windows when
    OneDrive is mid-sync — partial writes have happened in production)."""
    import os as _os
    cfg_path = BASE_DIR / "config.json"
    tmp_path = cfg_path.with_suffix(".json.tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(CFG, f, indent=2, ensure_ascii=False)
        _os.replace(tmp_path, cfg_path)
    except Exception as e:
        log.warning(f"save_config failed: {e}")

# ── Data structures ──────────────────────────────────────────────
@dataclass
class Segment:
    id: int
    fr: str
    en: str
    spoken: bool = False
    fr_lower: str = ""
    fr_tokens: set = field(default_factory=set)
    # Optional: if set, overrides display's default fade_delay for this seg only.
    # Used for final lines / poetic beats that should linger (e.g., epitaph).
    # Seconds. None = use display's global fade_delay.
    hold_duration_seconds: Optional[float] = None

    def __post_init__(self):
        self.fr_lower = self.fr.lower().strip()
        self.fr_tokens = set(self.fr_lower.split())
        # Will be set after normalize_text is defined
        self._normalized = False

@dataclass
class AppState:
    # Script
    segments: list = field(default_factory=list)
    current_pos: int = 0
    current_scene: int = 0

    # Display
    current_subtitle: str = ""
    current_fr: str = ""
    mode: str = "B"
    confidence: float = 1.0
    fallback_timer: float = 0.0

    # Control
    running: bool = True
    paused: bool = False
    # Joris (2026-05-06): pause is "stop the world" — when paused goes
    # True we record the monotonic ts here. When pause flips back to
    # False, the elapsed pause-duration is added to every monotonic-anchor
    # field (show_started_at, _projection_anchor_at, last_match_ts) so
    # downstream projections behave as if the pause window never happened.
    # Without this shift, the expected-position projection would jump
    # forward by the pause duration on resume — defeating the purpose of
    # pause for diagnostic / operator review.
    _paused_at: Optional[float] = None
    websocket_clients: set = field(default_factory=set)

    # After a manual goto, relax anti-skip for the next few matches
    after_goto: int = 0  # countdown: >0 means recently jumped, relax skip protection

    # Skip-threshold decay: track how long / how many chunks we've gone without a match.
    # When the actor is speaking but the engine can't keep up, we relax thresholds so
    # a cascade of misses doesn't compound (see find_match anti-skip logic).
    no_match_count: int = 0          # consecutive NO_MATCH chunks (reset on any match)
    last_match_ts: float = 0.0       # time.monotonic() of last successful match

    # ──────────────────────────────────────────────────────────────────────────
    # Step 2 (2026-05-05): show-start tracking + live pace.
    # ──────────────────────────────────────────────────────────────────────────
    # Goal: when the matcher gets stuck for >15 NO_MATCH (i.e. neither Tier 1
    # nor Tier 2 can rescue), use the elapsed time since show start to estimate
    # WHERE the actor should be by now, then run an emergency wide-window
    # rescue around that estimated position. This is the structural fix for
    # multi-voice cascades (e.g. Thénardier scenes) where the matcher locks
    # onto an early segment and can't see the actor 50+ segments ahead.
    #
    # The fields here track the data we need; the emergency-mode logic that
    # CONSUMES them lands in Step 5. Step 2 only stores; behavior unchanged.
    #
    # Show-start anchor (set once per show, cleared on full reset):
    show_started_at: Optional[float] = None  # monotonic time when show truly started
    show_start_seg: Optional[int] = None     # segment index at that moment

    # Recent successful match events. Each entry is
    # (monotonic_ts: float, seg_idx: int). Appended on every successful Tier 1
    # MATCH (not Tier 2 — Tier 2 is the rescue path, its leaps would skew the
    # pace estimate; not manual goto either, for the same reason).
    #
    # Two consumers:
    #   - Step 3 (show-start detection): scan the last few entries to check
    #     for a "show actually started" pattern (first match near seg 0,
    #     followed by sustained progression).
    #   - Step 4 (live pace estimate): compute segs/sec over a rolling window
    #     so the Step 5 emergency rescue can extrapolate "where should the
    #     actor be now?" using THIS evening's empirical pace.
    #
    # Capped to last N entries by the producer to bound memory; old entries
    # discarded so the live pace adapts to recent acting speed (a slow Act 1
    # shouldn't pull down the pace estimate during a fast Act 2).
    _pace_history: list = field(default_factory=list)  # list[(monotonic_ts: float, seg_idx: int)]

    # Cockpit Mini v2 (2026-05-08): rolling history of monotonic timestamps at
    # which `no_match_count` was incremented. Used by
    # `_compute_tick_estimate_s` to estimate seconds-per-cascade-tick for the
    # client-side forecast extrapolation. Bounded to the last 30 entries
    # (~30s of cascade at typical pace) by the producer helper
    # `_record_no_match_tick`. Spec: COCKPIT_MINI_V1_SPEC.md (v2 section).
    _no_match_tick_history: list = field(default_factory=list)  # list[float]

    # Per-show TODO marker: when emergency mode actually fires (Step 5), we
    # log it. This counter is for telemetry / operator panel display so we can
    # see how often the system needed the rescue. Step 2 declares the field;
    # Step 5 increments it.
    _emergency_rescue_count: int = 0

    # Cooldown bookkeeping for emergency rescue (Step 5, 2026-05-05). Stores
    # the monotonic timestamp of the most recent successful rescue, so the
    # gate can refuse to fire again within EMERGENCY_COOLDOWN_S seconds —
    # avoids a thrash loop where the matcher is still confused after a
    # rescue and would otherwise rescue-rescue-rescue. None means never
    # fired this show (cooldown gate naturally passes).
    _last_emergency_rescue_at: Optional[float] = None

    # Empirical-projection re-anchor (Joris 2026-05-06): on every
    # successful match (Tier 1/2/3 or manual GOTO), we record the match
    # ts + seg_idx here. The empirical projection then computes
    # "expected seg now" by shifting the pace_table curve so the latest
    # match sits where the pace_table puts that seg. This keeps
    # show_started_at (and the cockpit show clock) stable while still
    # making the projection track reality after every leap.
    _projection_anchor_at: Optional[float] = None
    _projection_anchor_seg: Optional[int] = None

    # Empirical pace table loaded at startup (Step 5b, 2026-05-05).
    # dict[int, float] mapping seg_idx → median elapsed-seconds-since-show-
    # start, computed from past show logs by build_pace_table.py. Used as a
    # fallback for emergency rescue when the live pace estimate is stale
    # or unavailable. None means no table loaded; rescue then relies
    # exclusively on the live pace path.
    _pace_table: Optional[dict] = None

    # Audio recorder (R1, 2026-05-05). Captures the entire show's audio
    # to lossless FLAC for post-show diagnostic analysis. Initialized in
    # main() if recording_enabled in config. None means disabled.
    _recorder: object = None

    # Cockpit telemetry (T1, 2026-05-05). Bounded ring buffers for the
    # admin "matcher cockpit" UI. Each deque is appended to by the
    # producer helpers (record_match_event, record_no_match_event, etc.)
    # at the relevant call sites in the matcher pipeline. Persisted to
    # disk per-session in T4; exposed via REST + WS in T5.
    #
    # Cap rationale (sized for a ~75 min show with periodic 1Hz sampling):
    #   - match_events: ~1000 max (typical show 400-600 matches; cap above
    #     ceiling so we don't drop)
    #   - no_match_events: ~5000 max (Apr 30 had 1883; high-cascade shows
    #     can reach 5000)
    #   - cascade_series + position_series: 1Hz × 90 min = 5400 samples
    #   - rescue_events: 200 max (rescues are rare; per-show count <10)
    #   - settings_changes: 500 max (operator slider tweaks)
    _telemetry: dict = field(default_factory=lambda: {
        "match_events": deque(maxlen=2000),
        "no_match_events": deque(maxlen=5000),
        "cascade_series": deque(maxlen=6000),
        "position_series": deque(maxlen=6000),
        "audio_series": deque(maxlen=6000),  # 1Hz sample of latest audio RMS energy
        "rescue_events": deque(maxlen=200),
        "settings_changes": deque(maxlen=500),
        # Operator-dropped named flags ("Mark moment" button in cockpit)
        "marks": deque(maxlen=200),
    })

    # Most recent audio RMS energy from the streaming pipeline (updated
    # every ~100ms by StreamingAudioPipeline.feed). The 1Hz cockpit
    # sampler reads this for the audio_series telemetry buffer.
    _last_audio_energy: float = 0.0

    # Last time streaming pipeline detected speech (energy > threshold).
    # Set in StreamingAudioPipeline.feed(); read by _clamp_during_silence
    # to freeze the expected_seg cursor when actor isn't speaking
    # (e.g., music interludes, pauses between scenes). 0.0 means "no
    # speech ever detected yet" — clamp falls through to live unchanged.
    _last_speech_ts: float = 0.0

    # Cockpit session metadata (T4, 2026-05-05). Set in main() at boot.
    # None means cockpit not yet initialized (early-init path safety).
    _cockpit_session_id: Optional[str] = None
    _cockpit_session_started_iso: Optional[str] = None
    _cockpit_session_path: object = None

    # Rehearsal log
    log_entries: list = field(default_factory=list)

    # Fix 2B (v5.4) — n-gram buffer: last 2 Parakeet transcriptions kept so we
    # can try matching the CONCATENATION ("je casse" + "le carreau") against
    # segs. Parakeet emits 2-4 word fragments that often can't score high
    # enough individually. Only used as a FALLBACK when the single-transcription
    # match fails or is low-conf — the concat attempt must score strictly
    # higher than the single-try to be accepted. Revert plan: comment out the
    # two usages in _process; leave the field defined (harmless no-op) or
    # reset to v5.4-pre commit 04122f7.
    _recent_transcriptions: list = field(default_factory=list)  # list[(monotonic_ts, fr_text)]

    # T1.5 Phase 3c (2026-05-11): rolling buffer of the most-recent FR
    # transcripts that resulted in NO_MATCH. Used by `_build_smear_query`
    # in t1_rerank.py to build a longer, multi-chunk query for the BGE
    # cross-encoder reranker (Joris locked decision: "smear, not single
    # chunk" — concat last N=4 NO_MATCH transcripts). Appended to at every
    # NO_MATCH site in `_process` (parallel + sequential paths). Bounded to
    # the last 10 entries (>4 the smear depth so we tolerate config bumps
    # without re-plumbing). Cleared on full state reset.
    _recent_no_match_transcripts: deque = field(default_factory=lambda: deque(maxlen=10))

    # T1.5 Phase 3c (2026-05-11): lazy-loaded BGEReranker (cross-encoder)
    # instance. Initialized once at server boot in main() iff
    # `t1_rerank_bge_enabled=true` AND the ONNX model + token cache exist
    # on disk. None when the feature flag is off OR the model files are
    # missing (graceful degrade — log a warning, continue without BGE).
    _bge_reranker: object = None

    # Script Editor v1 Phase 2 (2026-05-11): structural edits (split /
    # merge) write script.json on disk and set this flag True. The
    # operator MUST restart the server before any new edits — in-memory
    # state.segments is NOT mutated by structural edits, so a restart is
    # the cleanest way to pick up the new layout (load_script rebuilds
    # state.segments, _build_rare_token_index rebuilds the token index,
    # and embeddings.py + bge_rerank.py auto-invalidate their caches via
    # script_hash mismatch on boot). Cleared only by a server restart.
    _restart_required: bool = False

    # Phase 3 observability (2026-05-11): lazy file handle for per-call
    # rerank debug dumps. Opened on first dispatcher call when
    # `t1_rerank_debug_log` is true. None = not yet opened; False = init
    # failed (callback runs but skips JSONL write).
    _rerank_debug_jsonl: object = None

    # Pipeline references (set during init)
    _loop: object = None
    _whisper: object = None
    _vad: object = None

    # Exclusive mic mode: when browser audio arrives, we pause the local
    # sounddevice stream to avoid double-feeding the pipeline. _local_stream
    # holds the sd.InputStream handle. _remote_last_ts tracks the monotonic
    # timestamp of the last browser audio frame; when it goes stale (>2s) we
    # resume the local stream.
    _local_stream: object = None      # sd.InputStream, set in main()
    _remote_last_ts: float = 0.0      # time.monotonic() of last browser audio frame
    _local_paused: bool = False       # whether we've paused the local stream

    # Recent broadcast history (v5.6 stack mode, Apr 22):
    # List of {"en": str, "ts": float, "seg_id": int}, most-recent last.
    # Capped at 5 entries. Used by broadcast_subtitle to attach `context`
    # (the N previous broadcast lines) to the WebSocket payload when
    # context_lines_count > 0. Cleared on GOTO to avoid showing pre-jump
    # lines as context after a manual jump.
    _recent_broadcasts: list = field(default_factory=list)

    # What the client is currently displaying (v5.6 ghost-prevention, Apr 23):
    # Set of EN strings the last broadcast put on the audience's screen =
    # {last broadcast's en} ∪ last broadcast's context array. When Case B
    # builds context from _recent_broadcasts, we only include entries whose
    # en is ALREADY in this set — they're still visible on the client and
    # re-showing them doesn't resurrect a ghost. Entries that dropped off
    # (because the last broadcast went solo, fade-out cleared DOM, or any
    # other visible-state change) are NOT in this set so they can't ghost.
    # Reset on GOTO / reset_to_start / clear.
    _visible_on_client: set = field(default_factory=set)

    # Rare-token index (v5.5 B1 fix, Apr 21):
    # token_freq[token] = count of distinct segs containing this normalized token.
    # Computed once after load_script. Used in find_match to penalize forward
    # skips whose only evidence is a rare-token overlap — these are typically
    # false matches on distinctive words that happen to recur later in the script
    # (e.g. "Luxembourg" in the Apr 21 rehearsal log: seg 417 was matched, then
    # The operator repeated "promenade au jardin du Luxembourg", matcher jumped
    # +8 to seg 426 because 426 also contains "Luxembourg"). The rare-token
    # penalty -0.15 drops the borderline match under threshold, producing a
    # NO_MATCH (safer) instead of a 9-seg false skip.
    token_freq: dict = field(default_factory=dict)
    rare_threshold: int = 0  # tokens appearing in ≤ this many segs are "rare"

state = AppState()

# ── Script loading ───────────────────────────────────────────────
def load_script(path: str) -> list[Segment]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    segments = [
        Segment(
            id=s["id"],
            fr=s["fr"],
            en=s["en"],
            hold_duration_seconds=s.get("hold_duration_seconds"),
        )
        for s in data.get("segments", [])
    ]
    n_holds = sum(1 for s in segments if s.hold_duration_seconds is not None)
    log.info(f"Loaded {len(segments)} segments from {path} ({n_holds} with hold_duration_seconds)")
    return segments

def _build_rare_token_index(segments: list[Segment], rare_pct: float = 0.05) -> tuple[dict, int]:
    """Count how many segments each normalized token appears in.

    Returns (token_freq, rare_threshold) where:
    - token_freq[token] = number of distinct segs containing this token
    - rare_threshold = int(len(segments) * rare_pct), clamped to >=1

    Tokens with freq <= rare_threshold are considered "rare" — appearing in
    5% or fewer of segments. Used by find_match to penalize forward skips
    whose only shared evidence with the winner is a rare token (likely a
    false positive on a distinctive word that happens to recur later).

    Must be called AFTER normalize_text is defined (it's called from main()
    post-load_script, not from load_script itself — to avoid forward ref).
    """
    from collections import Counter
    freq: Counter = Counter()
    for seg in segments:
        # Use the same normalization the matcher will use.
        normalized = normalize_text(seg.fr)
        for token in set(normalized.split()):
            freq[token] += 1
    threshold = max(1, int(len(segments) * rare_pct))
    n_rare = sum(1 for c in freq.values() if c <= threshold)
    log.info(
        f"Rare-token index built: {len(freq)} distinct tokens, "
        f"{n_rare} rare (≤{threshold} occurrences out of {len(segments)} segs)"
    )
    return dict(freq), threshold

# ── Text normalization ───────────────────────────────────────────
FR_NUMBERS = {
    "0": "zéro", "1": "un", "2": "deux", "3": "trois", "4": "quatre",
    "5": "cinq", "6": "six", "7": "sept", "8": "huit", "9": "neuf",
    "10": "dix", "11": "onze", "12": "douze", "13": "treize", "14": "quatorze",
    "15": "quinze", "16": "seize", "17": "dix-sept", "18": "dix-huit", "19": "dix-neuf",
    "20": "vingt", "25": "vingt-cinq", "30": "trente", "40": "quarante",
    "50": "cinquante", "60": "soixante", "100": "cent", "1795": "mille sept cent quatre-vingt-quinze",
    "1796": "mille sept cent quatre-vingt-seize", "1815": "mille huit cent quinze",
    "24601": "vingt-quatre mille six cent un",
}

def normalize_text(text: str) -> str:
    """Normalize text for matching: lowercase, expand numbers, strip accents."""
    import re
    t = text.lower().strip()
    # Replace digits with French words
    for num, word in sorted(FR_NUMBERS.items(), key=lambda x: -len(x[0])):
        t = re.sub(r'\b' + num + r'\b', word, t)
    return t

# ── Fuzzy matching engine ────────────────────────────────────────
def similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()

def token_overlap(a: str, b: str) -> float:
    tokens_a = set(a.lower().split())
    tokens_b = set(b.lower().split())
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / min(len(tokens_a), len(tokens_b))

def _score_candidates_in_window(transcription: str, segments: list[Segment],
                                 current_pos: int) -> list[tuple[int, float]]:
    """T1 per-candidate scoring loop (Phase 1 T1.5, 2026-05-11).

    Extracted from `find_match` so both `find_match` (top-1 with B1 / Fix-A
    refinement) and `find_match_topk` (top-K for reranker) share the exact
    same per-candidate score computation. Behavior-preserving refactor: the
    body below is byte-for-byte the original `find_match` scoring loop.

    Returns `[(idx, score), ...]` for every non-spoken candidate in the
    forward/backward window. Scores include the dynamic forward bias.

    The caller is responsible for picking the winner, applying any
    post-hoc penalties (B1 rare-echo, NEIGHBOR_TIEBREAK), and enforcing
    `adaptive_match_threshold` / `anti_skip_floor` / `match_threshold`.
    """
    if not transcription.strip() or not segments:
        return []

    window_fwd = CFG.get("match_window_forward", 15)
    window_bwd = CFG.get("match_window_backward", 3)

    start = max(0, current_pos - window_bwd)
    end = min(len(segments), current_pos + window_fwd)

    trans_lower = normalize_text(transcription)
    trans_tokens = set(trans_lower.split())

    scored: list[tuple[int, float]] = []

    for i in range(start, end):
        seg = segments[i]
        if seg.spoken:
            continue

        # Normalize segment on first access
        if not seg._normalized:
            seg.fr_lower = normalize_text(seg.fr)
            seg.fr_tokens = set(seg.fr_lower.split())
            seg._normalized = True

        # Smart matching: compare transcription against segment prefix
        # (actor may have only said the beginning of a long segment)
        seg_words = seg.fr_lower.split()
        trans_words = trans_lower.split()
        n_trans = len(trans_words)

        if n_trans == 0:
            continue

        # Compare against the first N words of the segment (where N = transcription length + margin)
        prefix_len = min(len(seg_words), n_trans + 3)
        seg_prefix = " ".join(seg_words[:prefix_len])
        seg_prefix_tokens = set(seg_words[:prefix_len])

        # Token overlap against prefix (not full segment)
        if trans_tokens and seg_prefix_tokens:
            tok_score = len(trans_tokens & seg_prefix_tokens) / min(len(trans_tokens), len(seg_prefix_tokens))
        else:
            tok_score = 0.0

        # Also check full segment overlap (for longer transcriptions)
        if trans_tokens and seg.fr_tokens:
            full_tok_score = len(trans_tokens & seg.fr_tokens) / min(len(trans_tokens), len(seg.fr_tokens))
            tok_score = max(tok_score, full_tok_score)

        # Sequence similarity against prefix
        if tok_score > 0.15:
            seq_score = similarity(trans_lower, seg_prefix)
            # Also try full segment
            full_seq = similarity(trans_lower, seg.fr_lower)
            seq_score = max(seq_score, full_seq)
        else:
            seq_score = tok_score * 0.5

        score = 0.6 * seq_score + 0.4 * tok_score

        # Forward bias: bonus for expected next segment.
        # DYNAMIC bias (Apr 16 tweak) — bonus magnitude depends on the word
        # count of the transcription, because raw (seq+token) scores scale
        # with data richness:
        #   - Short transcriptions (<5 words) max out around 0.48-0.55 raw;
        #     they need a LARGER bias to cross the 0.60 match threshold.
        #   - Long transcriptions (>12 words) commonly reach 0.75-0.90 raw;
        #     they need a SMALLER bias so a semi-similar neighbouring segment
        #     can't be pushed over the line into a false positive.
        # The far-skip branch (distance > 2) is intentionally unchanged — no
        # data-size dependence there; it's a pure geometry-based taper.
        distance = abs(i - current_pos)
        if distance == 0:
            # Exact next expected line.
            if n_trans < 5:
                fwd_bonus = 0.18   # thin data needs more help to reach threshold
            elif n_trans <= 12:
                fwd_bonus = 0.12   # previous static default — retained for mid-length
            else:
                fwd_bonus = 0.08   # rich data already crosses threshold on merit
        elif distance <= 2:
            # Small forward skip (1 or 2 segments ahead).
            if n_trans < 5:
                fwd_bonus = 0.10
            elif n_trans <= 12:
                fwd_bonus = 0.06   # previous static default
            else:
                fwd_bonus = 0.04
        else:
            # Far skip — unchanged tapered bonus.
            fwd_bonus = max(0, 0.03 - distance * 0.002)

        score += fwd_bonus
        scored.append((i, score))

    return scored


def find_match(transcription: str, segments: list[Segment], current_pos: int) -> Optional[tuple[int, float]]:
    if not transcription.strip() or not segments:
        return None

    threshold = CFG.get("match_threshold", 0.50)
    window_fwd = CFG.get("match_window_forward", 15)
    window_bwd = CFG.get("match_window_backward", 3)
    start = max(0, current_pos - window_bwd)

    trans_lower = normalize_text(transcription)
    trans_tokens = set(trans_lower.split())

    # Per-candidate scoring delegated to shared helper (Phase 1 T1.5).
    scored = _score_candidates_in_window(transcription, segments, current_pos)

    best_idx = -1
    best_score = 0.0
    for i, score in scored:
        if score > best_score:
            best_score = score
            best_idx = i

    # ── Fix B1 (v5.5, 2026-04-21): rare-token echo-of-spoken penalty ───
    # Motivation: Apr 21 rehearsal log, 10:29:38. After seg 417 ("...au
    # jardin du Luxembourg") was matched, The operator repeated "Promenade
    # au jardin du Luxembourg" a second time. Matcher jumped +8 to seg 426
    # which ALSO contains "Luxembourg" ("Nous n'irons plus au Luxembourg").
    # False positive: a 9-seg false jump because seg 417 was already marked
    # spoken and thus invisible to the matcher, while seg 426 shared the
    # same rare distinctive word.
    #
    # Key insight to distinguish THIS bug from LEGITIMATE far-skips (e.g.
    # the Apr 21 skip=6 to seg 484 "Pour sortir de l'égout" — actor really
    # skipped lines): a LEGITIMATE skip says something not present earlier.
    # An ECHO REPETITION says something that was already in a spoken seg.
    #
    # Rule: when winner is a far forward skip (dist > 2), scan recently
    # spoken segs (up to 3 back from current_pos). If any spoken seg's
    # tokens would ALSO explain every heard content-word token, then the
    # transcription is plausibly a repetition of that spoken line — apply
    # -0.15 penalty to the far-skip match. Otherwise, the far-skip match
    # is probably legitimate (actor really advanced).
    #
    # Contrast with NEIGHBOR_TIEBREAK below: that rule only considers
    # non-spoken closer segs. B1 looks BACKWARD at spoken segs, catching
    # the "actor repeats last line" pattern NEIGHBOR_TIEBREAK can't see.
    if (best_idx >= 0 and state.token_freq
            and abs(best_idx - current_pos) > 2):
        best_seg = segments[best_idx]
        if not best_seg._normalized:
            best_seg.fr_lower = normalize_text(best_seg.fr)
            best_seg.fr_tokens = set(best_seg.fr_lower.split())
            best_seg._normalized = True
        shared = trans_tokens & best_seg.fr_tokens
        # French stopwords — filter out function words; content overlap is
        # what anchors a match (rare distinctive tokens alone are suspect).
        _FR_STOPWORDS = {
            "le", "la", "les", "l", "un", "une", "des", "de", "du", "d",
            "au", "aux", "à", "a", "et", "ou", "où", "ni", "mais", "donc",
            "car", "or", "que", "qui", "quoi", "dont", "si", "pour", "par",
            "en", "sur", "sous", "dans", "avec", "sans", "vers", "chez",
            "ce", "ces", "cet", "cette", "son", "sa", "ses", "mon", "ma",
            "mes", "ton", "ta", "tes", "notre", "nos", "votre", "vos",
            "leur", "leurs", "je", "tu", "il", "elle", "on", "nous", "vous",
            "ils", "elles", "me", "te", "se", "lui", "leur", "y",
            "ne", "pas", "plus", "ni", "est", "es", "êtes", "sommes",
            "sont", "suis", "était", "étais", "étaient", "été", "être",
            "ai", "as", "avons", "avez", "ont", "avait", "avaient",
            "eu", "avoir", "fait", "faire", "fais", "faites", "font",
            "c", "n", "t", "s", "m", "j", "qu",
        }
        content_shared = {t for t in shared if t not in _FR_STOPWORDS}
        has_rare_content = any(
            state.token_freq.get(t, 0) <= state.rare_threshold
            for t in content_shared
        )
        # Only worth investigating if far-skip is supported by at least one
        # rare content word (the suspicious "distinctive word only" pattern).
        if content_shared and has_rare_content:
            trans_content = {t for t in trans_tokens if t not in _FR_STOPWORDS}
            # Look backward up to 3 segs from current_pos for an echo source.
            # We tolerate ≤1 "novel" content-token (accounts for singular vs
            # plural, conjugation variants: "promenade" vs "promenades",
            # "dit" vs "disais" — Parakeet fragments often differ from the
            # scripted form by one inflection).
            echo_start = max(0, current_pos - 3)
            n_trans_content = len(trans_content)
            for j in range(echo_start, current_pos):
                spoken_seg = segments[j]
                if not spoken_seg.spoken:
                    continue
                if not spoken_seg._normalized:
                    spoken_seg.fr_lower = normalize_text(spoken_seg.fr)
                    spoken_seg.fr_tokens = set(spoken_seg.fr_lower.split())
                    spoken_seg._normalized = True
                spoken_content = {t for t in spoken_seg.fr_tokens
                                  if t not in _FR_STOPWORDS}
                if not trans_content:
                    break
                missing = trans_content - spoken_content
                # Allow up to 1 token variation (inflection tolerance), but
                # require at least 2 matching content tokens for non-trivial
                # echo (so a single-token transcription doesn't false-trigger).
                if (len(missing) <= 1
                        and n_trans_content - len(missing) >= 2):
                    orig_score = best_score
                    best_score -= 0.15
                    log.info(
                        f"RARE_ECHO_FAR_SKIP_PENALTY: seg={best_seg.id} "
                        f"dist={abs(best_idx - current_pos)} "
                        f"echoes spoken seg={spoken_seg.id} "
                        f"content={sorted(trans_content)[:4]} "
                        f"missing={sorted(missing) or 'none'} "
                        f"score {orig_score:.2f}→{best_score:.2f}"
                    )
                    break  # first matching echo source is enough

    # ── Fix A (v5.3.1): distinctive-word test for forward skips ─────
    # Problem case: seg 75 ends with "j'ai été à une auberge," and seg 76
    # begins "J'ai été à une autre auberge on m'a dit...". When the actor
    # says seg 75 and Parakeet outputs "j'ai été à une auberge," the phrase
    # appears in BOTH segments. The literal-text scorer can mildly prefer
    # seg 76 (shorter seg, phrase at the start) and skip past seg 75.
    #
    # Insight: seg 76 has words seg 75 LACKS ("autre", "on", "va-t'en"). If
    # the actor has actually moved to seg 76, at least one of those words
    # must appear in the transcription. If NONE does, the transcription is
    # perfectly explained by the CLOSER seg and the scorer's preference is a
    # false skip.
    #
    # Rule: when the winner is a forward skip (dist ≥ 1), scan any closer
    # non-spoken seg. If (a) its token set CONTAINS every heard token, and
    # (b) the winner has at least one token that's neither in the candidate
    # nor in the transcription (a "distinctive" unheard word), prefer the
    # closer seg. Narrow: unrelated segs fail (a); harmless for truly new
    # content where the actor says something not in the closer seg.
    if best_idx >= 0 and best_score >= threshold:
        best_seg = segments[best_idx]
        best_dist = abs(best_idx - current_pos)

        if best_dist >= 1 and trans_tokens:
            # Strip punctuation so "auberge," == "auberge"
            def _clean(tok):
                return tok.strip(".,;:!?\"'«»-–—")
            trans_clean = {_clean(t) for t in trans_tokens}
            trans_clean.discard("")
            best_clean = {_clean(t) for t in best_seg.fr_tokens}
            best_clean.discard("")

            for j in range(start, best_idx):
                cand = segments[j]
                if cand.spoken:
                    continue
                if not cand._normalized:
                    cand.fr_lower = normalize_text(cand.fr)
                    cand.fr_tokens = set(cand.fr_lower.split())
                    cand._normalized = True
                cand_clean = {_clean(t) for t in cand.fr_tokens}
                cand_clean.discard("")

                # (a) does the closer seg contain every heard word?
                missing = trans_clean - cand_clean
                if missing:
                    continue  # no, it doesn't explain the transcription

                # (b) does the winner have distinctive words the actor didn't say?
                distinctive = best_clean - cand_clean - trans_clean
                if not distinctive:
                    continue  # no distinctive evidence → scorer's preference is fine

                c_dist = abs(j - current_pos)
                log.info(
                    f"NEIGHBOR_TIEBREAK: preferred closer seg={cand.id} "
                    f"(dist={c_dist}) over seg={best_seg.id} (dist={best_dist}) "
                    f"— heard words fit seg {cand.id} fully; seg {best_seg.id} "
                    f"has unheard distinctive words {sorted(distinctive)[:3]}"
                )
                best_idx = j
                best_seg = cand
                best_dist = c_dist
                # Keep best_score unchanged — downstream confidence gates still
                # reject if the original score was borderline. This is a
                # structural tiebreak, not a rescore.
                break  # first closer better-fit wins

    if best_idx >= 0:
        # Adaptive threshold (2026-05-05 evening, Joris's vision):
        # for far candidates (beyond default match_window_forward),
        # require a higher score. Inside the default window, threshold
        # stays at the configured base. Far matches need stronger evidence
        # to protect against junk transcriptions ("Tá foda isso!", "Thank
        # you", etc.) accidentally matching some random distant segment.
        # `far_distance` is the largest reach Tier 1 will see in practice
        # — the search window's upper bound.
        distance = best_idx - current_pos  # signed; backward gets base
        far_distance = window_fwd  # Tier 1's own window edge
        # NOTE: in practice match_window_forward is small enough that
        # this barely scales — the bigger wins come from Tier 2/3 where
        # the matcher tries far ahead. But this preserves the
        # consistency: same scaling rule everywhere.
        effective_threshold = adaptive_match_threshold(
            base=threshold,
            distance=abs(distance) if distance >= 0 else -1,
            far_distance=far_distance,
        )
        if best_score >= effective_threshold:
            return (best_idx, best_score)
    return None


def find_match_topk(transcription: str, segments: list[Segment],
                     current_pos: int, k: int = 5) -> list[tuple[int, float]]:
    """Return top-K T1 candidates above all gating thresholds (Phase 1 T1.5).

    Foundation for the upcoming reranker (Phase 2: closeness-prior;
    Phase 3: cross-encoder). With `k=1` the returned list is intended to
    be a drop-in replacement for `find_match` when no reranker is active,
    BUT NOTE: this function does NOT apply the B1 rare-token echo penalty
    or NEIGHBOR_TIEBREAK refinement (those are top-1-only refinements
    inside `find_match`). Phase 1 callers either keep using `find_match`
    (flag OFF — default) or accept the slightly different top-1 behavior
    with the flag ON. The `t1_rerank_enabled` flag defaults to false so
    production behavior is unchanged.

    Each candidate must clear THREE gates (per-candidate, not winner-only):
      1. raw score >= match_threshold (CFG: match_threshold)
      2. raw score >= adaptive_match_threshold(base, distance, window_fwd)
         — distance-aware ramp (mild for T1 since window is small)
      3. raw score >= anti_skip_floor(skip_count, state.no_match_count)
         — anti-skip safety: skip≥11 hard-blocks; skip 1-10 decays with
         cascade. skip<=0 (backward / current_pos) always passes.

    Sorted descending by score. Length <= k.
    """
    if not transcription.strip() or not segments or k <= 0:
        return []

    threshold = CFG.get("match_threshold", 0.50)
    window_fwd = CFG.get("match_window_forward", 15)

    scored = _score_candidates_in_window(transcription, segments, current_pos)
    if not scored:
        return []

    cascade = state.no_match_count

    accepted: list[tuple[int, float]] = []
    for idx, score in scored:
        if score < threshold:
            continue
        distance = idx - current_pos  # signed; backward → base
        eff_thr = adaptive_match_threshold(
            base=threshold,
            distance=abs(distance) if distance >= 0 else -1,
            far_distance=window_fwd,
        )
        if score < eff_thr:
            continue
        skip_count = distance  # forward skip; <=0 means backward/current
        floor = anti_skip_floor(skip_count, cascade)
        if score < floor:
            continue
        accepted.append((idx, score))

    accepted.sort(key=lambda x: x[1], reverse=True)
    return accepted[:k]


def find_match_topk_relaxed(transcription: str, segments: list[Segment],
                              current_pos: int, k: int = 5
                              ) -> list[tuple[int, float]]:
    """Return top-K T1 candidates WITHOUT the soft filters (Option X, 2026-05-11).

    Architectural shift: when a reranker (closeness + BGE) is wired in,
    T1 should be a CHEAP SHORTLIST, not the gatekeeper. The reranker has
    much better semantic discrimination — but it never sees a candidate
    that T1 already rejected via match_threshold or adaptive_threshold.
    That's why 99% of rerank calls saw only 0 or 1 candidate: T1's
    filters killed everything before BGE ever ran.

    This function drops Filter A (match_threshold) and Filter B
    (adaptive_match_threshold). It KEEPS Filter C (anti_skip_floor),
    specifically the skip>=11 HARD BLOCK — that's a safety rail
    against runaway-anchor regressions (2026-05-09 Mac replay scar),
    not a quality filter.

    The caller is expected to re-apply a final acceptance threshold to
    the WINNER (post-rerank fused score), so weak T1 matches that BGE
    couldn't rescue still get rejected.

    Returns top-K by RAW T1 score (the reranker re-orders). Length <= k.
    """
    if not transcription.strip() or not segments or k <= 0:
        return []

    scored = _score_candidates_in_window(transcription, segments, current_pos)
    if not scored:
        return []

    cascade = state.no_match_count

    # Apply ONLY filter C (anti_skip_floor) — the skip>=11 hard block is
    # the only structural safety rail we preserve. Everything else is
    # soft-rejection that the reranker will reconsider.
    accepted: list[tuple[int, float]] = []
    for idx, score in scored:
        skip_count = idx - current_pos
        floor = anti_skip_floor(skip_count, cascade)
        # skip>=11 hard-block: floor returns 1.01, no score can pass.
        # skip 1-10 floor decays with cascade — we still respect it to
        # keep the 2026-05-09 Mac regression defense intact even when
        # the rerank pipeline is on.
        if skip_count >= 11 and score < floor:
            # Hard block ONLY — don't soft-filter skip 1-10 anymore.
            # Those are exactly the candidates we want BGE to evaluate.
            continue
        accepted.append((idx, score))

    accepted.sort(key=lambda x: x[1], reverse=True)
    return accepted[:k]


# ── English-hallucination filter ─────────────────────────────────
# Parakeet TDT v3 has no forced-language parameter and frequently emits
# English phrases on short/noisy chunks ("Yeah", "Mm-hmm", "Whom the pen",
# "Good encouragement", etc.). These never match the French script, but they
# still bump state.no_match_count and state.last_match_ts, which triggers
# RELAX_SKIP and can then let a low-confidence skip through. They also fill
# the queue with garbage and cause stale-drops.
#
# This filter catches the obvious cases cheaply (no external deps): a set of
# ~100 unambiguously-English function words. If >60% of tokens in the
# transcription are in that set, we skip matching entirely.
#
# Design choices:
# - Conservative: we exclude any word that's also common in French (on, a,
#   ou, si, ma, me, le, la, les, un, des, de, du) to avoid false positives.
# - Short transcriptions (1-2 tokens): require that ALL tokens be in the set
#   before flagging — borderline single-words like "yeah" still get caught,
#   but "oui" (not in set) never does.
# - French diacritics (é, è, à, ù, ç, ô, î, â, ê, û, œ, æ, ï, ë, ü, ÿ) are a
#   strong French signal — never filter a transcription that contains one.
ENGLISH_FUNCTION_WORDS = {
    # core function words
    "the", "is", "are", "and", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did",
    "can", "could", "would", "should", "will", "shall", "may", "might", "must",
    "not", "no", "yes", "yeah", "yep", "nope",
    "mm", "hmm", "mmhmm", "mmm", "uh", "uhhuh", "um", "er", "ah", "oh",
    "okay", "ok", "alright", "right", "well",
    "but", "or", "if", "so", "than", "then", "because", "though", "although",
    "while", "whilst", "whereas", "whether",
    # pronouns
    "i", "im", "ill", "ive", "id",
    "you", "youre", "youve", "youll", "your", "yours",
    "he", "hes", "his", "him", "himself",
    "she", "shes", "her", "hers", "herself",
    "it", "its", "itself",
    "we", "were", "weve", "well", "our", "ours", "us",
    "they", "them", "their", "theirs", "theyre", "theyve", "theyll",
    "who", "whom", "whose", "which", "that", "this", "these", "those", "what",
    # prepositions
    "of", "in", "on", "at", "for", "to", "from", "with", "without", "by",
    "about", "into", "onto", "upon", "over", "under", "through", "across",
    "against", "between", "among", "during", "before", "after", "behind",
    "beside", "beyond", "near", "off", "out", "up", "down",
    # common adverbs / quantifiers
    "just", "like", "very", "really", "quite", "rather", "such",
    "here", "there", "now", "then", "today", "tomorrow", "yesterday",
    "always", "never", "ever", "often", "sometimes", "usually",
    "all", "any", "every", "each", "both", "either", "neither", "some",
    "much", "many", "more", "most", "less", "least", "few", "several",
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    # common copular/filler words
    "good", "bad", "old", "new", "first", "last", "next", "same", "own", "sure",
    "thing", "things", "something", "anything", "nothing", "everything",
    "someone", "anyone", "everyone", "nobody",
    "whom", "pen",  # from observed hallucinations
    "encouragement",  # from observed hallucinations
}

# French-specific diacritics. Presence of any of these characters is a strong
# signal the transcription is genuinely French — we don't filter it.
FRENCH_DIACRITICS = set("éèêëàâäîïôöùûüÿçœæÉÈÊËÀÂÄÎÏÔÖÙÛÜŸÇŒÆ")


def is_english_transcription(text: str) -> bool:
    """Return True if `text` looks like an English hallucination from Parakeet.

    Heuristic:
    1. If the text contains a French-specific diacritic (é, è, ç, ...), return
       False. French text is safe.
    2. Tokenize on whitespace + strip punctuation from each token.
    3. For 1-2 token transcriptions: all non-empty tokens must be in the English
       set to flag. (Avoids catching ambiguous single words that might be French.)
    4. For longer transcriptions: flag if >60% of tokens are in the English set.

    Pure Python, no external dependencies.
    """
    if not text:
        return False

    # Fast path: any French diacritic = trust the transcription as French.
    for ch in text:
        if ch in FRENCH_DIACRITICS:
            return False

    # Tokenize: lowercase, strip common punctuation, split on whitespace.
    # We also strip apostrophes INSIDE tokens so "i'm" → "im", "whom's" → "whoms".
    import re
    # Replace curly/straight apostrophes and dashes with nothing/space
    cleaned = text.lower()
    cleaned = cleaned.replace("'", "").replace("\u2019", "").replace("\u2018", "")
    cleaned = cleaned.replace("-", " ").replace("\u2014", " ").replace("\u2013", " ")
    # Strip remaining punctuation
    cleaned = re.sub(r"[^a-z\s]", " ", cleaned)
    tokens = [t for t in cleaned.split() if t]

    if not tokens:
        return False

    english_hits = sum(1 for t in tokens if t in ENGLISH_FUNCTION_WORDS)

    # Very short transcriptions (1-2 tokens): require EVERY token to be
    # unambiguously English. This catches "yeah", "mm hmm", "whom", "um"
    # while letting "oui", "non", "la", "bon" through to find_match.
    if len(tokens) <= 2:
        return english_hits == len(tokens)

    # Longer: >60% English-word density.
    ratio = english_hits / len(tokens)
    return ratio > 0.60


def get_upcoming_prompt(segments: list[Segment], current_pos: int, max_chars: int = 500) -> str:
    parts = []
    chars = 0
    for i in range(current_pos, min(len(segments), current_pos + 10)):
        text = segments[i].fr
        if chars + len(text) > max_chars:
            break
        parts.append(text)
        chars += len(text)
    return " ".join(parts)


# ── Show-start detection (Step 3, 2026-05-05) ────────────────────
# Goal: identify the moment the actor truly started the show, distinguishing
# from operator-side testing (mic check, restart sequences, mid-rehearsal
# replays). Once detected, we anchor `state.show_started_at` and
# `state.show_start_seg`; downstream code (Step 5) uses that anchor with the
# live pace estimate to guide an emergency wide-window rescue when the
# matcher is deeply stuck.
#
# Heuristic — show "really started" iff ALL of:
#   1. show_started_at is not already set (fire once)
#   2. _pace_history has at least SHOW_START_MIN_MATCHES entries
#   3. The OLDEST entry in _pace_history is at seg_idx ≤ SHOW_START_MAX_FIRST_SEG
#      (the show begins near segment 0; an actor mid-show resuming after a
#      goto would land at a high seg, which we don't treat as a fresh start)
#   4. All entries are in segment-order (monotonically non-decreasing seg_idx) —
#      uninterrupted forward progression, not a back-and-forth test pattern
#   5. Time span from oldest to newest entry ≤ SHOW_START_MAX_WINDOW_S (5 min) —
#      a tight cluster of matches, not a sparse pre-show rehearsal
#
# Manual goto clears _pace_history (handled in the goto handler), so a buffer
# never spans across an operator-driven jump. This means the heuristic is
# reading uninterrupted match runs only.
SHOW_START_MIN_MATCHES = 3  # was 5; lowered 2026-05-05 evening per Joris —
                             # 5 was too strict, rarely fired in dev/rehearsal
                             # because matcher is hot-cold at start. 3 mirrors
                             # the Tier 2 gate by symmetry.
SHOW_START_MAX_FIRST_SEG = 2
SHOW_START_MAX_WINDOW_S = 300.0  # 5 minutes
PACE_HISTORY_MAX_ENTRIES = 60    # rolling cap; ~7 minutes at 8 segs/min


def _maybe_mark_show_started(state_obj) -> bool:
    """Check the show-start heuristic against state._pace_history.

    Called AFTER a successful Tier 1 MATCH is appended to _pace_history.
    Returns True iff the heuristic fired this call (state was mutated).

    Idempotent: subsequent calls do nothing once show_started_at is set.
    Pure inspection of _pace_history — does NOT pop entries; the producer
    is responsible for capping the list.
    """
    if state_obj.show_started_at is not None:
        return False  # already started; nothing to do

    history = state_obj._pace_history
    if len(history) < SHOW_START_MIN_MATCHES:
        return False

    # Look at the LAST SHOW_START_MIN_MATCHES entries — the most recent run.
    # An older test sequence at the start of _pace_history wouldn't anchor the
    # show; it's the recent uninterrupted run that matters.
    recent = history[-SHOW_START_MIN_MATCHES:]
    first_ts, first_seg = recent[0]
    last_ts, last_seg = recent[-1]

    # Condition 3: started near beginning
    if first_seg > SHOW_START_MAX_FIRST_SEG:
        return False

    # Condition 4: monotonically non-decreasing seg_idx
    for i in range(1, len(recent)):
        if recent[i][1] < recent[i - 1][1]:
            return False

    # Condition 5: tight time window
    if last_ts - first_ts > SHOW_START_MAX_WINDOW_S:
        return False

    # Anchor the show.
    state_obj.show_started_at = first_ts
    state_obj.show_start_seg = first_seg
    log.info(
        f"SHOW_STARTED: anchored at seg={first_seg} (ts=monotonic+0.0). "
        f"Last {len(recent)} matches spanned {last_ts - first_ts:.1f}s "
        f"from seg={first_seg} to seg={last_seg}."
    )
    return True


def _reanchor_on_match(state_obj, ts: float, seg_idx: int) -> None:
    """Re-anchor the empirical projection AND the show clock on every match.

    Called after every successful Tier 1/2/3 match (and manual GOTO).

    Joris's spec (2026-05-06 morning, supersedes the 2026-05-06 evening
    "projection-only" design):

      Every voice match — and every manual GOTO — fully re-anchors the
      cockpit. The "current chunk" and the "current time" both derive
      from the latest match. Example: actor matched at seg 30; pace_table
      says seg 30 = 5 minutes elapsed; the cockpit clock snaps to 5:00
      and seg 30 becomes the projection origin.

      Why: the cockpit clock is a REFERENCE FRAME for the search window
      (Tier 3 rescue) and the expected-chunk projection — not a stopwatch.
      The operator doesn't try to read elapsed time off it. So we anchor
      it to "where pace_table says we should be at this seg" so all
      downstream logic (rescue gate cooldowns, search-window expansion,
      empirical projection) reads truthfully against a clean reference.

      Concrete consequence: if Tier 3 rescue then fires after 25+ misses,
      it computes its expected_seg from `now - show_started_at` (= pace
      since the matched seg), which is exactly what we want — the search
      window expands forward and backward from "where we last saw the
      actor" not "where we anchored 30 minutes ago".

    Always sets:
      _projection_anchor_at  = ts of latest match
      _projection_anchor_seg = seg_idx of latest match

    Sets show_started_at IFF a pace_table is loaded:
      show_started_at = ts - pace_table[seg_idx]   (closest if sparse)

    If no pace_table: leave show_started_at alone — we have no way to
    compute the right offset. Clock falls back to whatever was set
    previously (could be None pre-show, or the prior anchor).
    """
    state_obj._projection_anchor_at = float(ts)
    state_obj._projection_anchor_seg = int(seg_idx)

    # Re-anchor show_started_at via pace_table
    pace_table = getattr(state_obj, "_pace_table", None)
    if pace_table:
        # Use exact match; fall back to closest seg if sparse table
        if seg_idx in pace_table:
            table_elapsed = float(pace_table[seg_idx])
        else:
            closest = min(pace_table.keys(), key=lambda s: abs(s - seg_idx))
            table_elapsed = float(pace_table[closest])
        state_obj.show_started_at = float(ts) - table_elapsed
        # Keep show_start_seg pinned to 0 — origin of the empirical curve
        # is always seg 0, only the time-shift moves.
        state_obj.show_start_seg = 0


def _record_match_for_pace(state_obj, ts: float, seg_idx: int) -> None:
    """Append a Tier 1 MATCH event to _pace_history, then run show-start
    detection. Caps the list to PACE_HISTORY_MAX_ENTRIES so memory is bounded
    and live-pace estimation tracks recent acting speed (a slow Act 1 doesn't
    drag down the pace estimate during a fast Act 2).

    Only Tier 1 matches feed pace — Tier 2 leaps and manual gotos would skew
    the estimate. The caller decides whether to invoke this helper.
    """
    state_obj._pace_history.append((ts, seg_idx))
    if len(state_obj._pace_history) > PACE_HISTORY_MAX_ENTRIES:
        # Drop oldest entries; preserve the rolling tail.
        state_obj._pace_history = state_obj._pace_history[-PACE_HISTORY_MAX_ENTRIES:]
    _maybe_mark_show_started(state_obj)


# ── Live pace estimator (Step 4, 2026-05-05) ─────────────────────
# Goal: estimate the actor's CURRENT rate of progress through the script
# using the most recent N successful Tier 1 matches. Step 5 will use this
# rate to extrapolate "where should the actor be by now?" when the matcher
# is deeply stuck.
#
# Why a rolling window (not show-wide average): theater pace is non-uniform.
# A slow Act 1 shouldn't drag down the pace estimate during a fast Act 2.
# A small recent window adapts to whatever section the actor is currently
# in. Empirically last ~10 matches ≈ last ~75s at typical 8 segs/min —
# enough data to stabilize, recent enough to track scene changes.
#
# Confidence model: combines three factors so Step 5 can decide whether
# to TRUST the estimate enough to extrapolate forward:
#   - Sample size: more entries → higher confidence (capped at full window).
#   - Direction: monotonic non-decreasing seg progression = honest pace;
#     any backward step (shouldn't happen given Tier 1 monotonic feeder
#     but defensive) → near-zero confidence, never extrapolate.
#   - Staleness: if the LAST match is recent, pace is current; if it's
#     been > LIVE_PACE_STALENESS_FULL_S since the last match, the actor
#     has paused or the matcher is stuck — pace estimate is likely wrong
#     direction-wise (actor probably moved while matcher missed), so
#     confidence decays linearly to near-zero.
LIVE_PACE_WINDOW_N = 10        # last N matches feed the estimate
LIVE_PACE_STALENESS_FRESH_S = 5.0   # within this much, full freshness
LIVE_PACE_STALENESS_FULL_S = 60.0   # beyond this, deep staleness penalty
LIVE_PACE_STALENESS_FLOOR = 0.05    # min confidence multiplier when very stale


def _compute_live_pace(state_obj, now: float) -> Optional[tuple[float, float]]:
    """Estimate the actor's current segs-per-second rate from _pace_history.

    Pure function — does NOT mutate state.

    Returns:
      (pace: float, confidence: float in [0, 1]) on success
      None when grounding is impossible (empty/single-entry history,
      degenerate zero time-span).

    Pace: total seg progression divided by total time span across the
    rolling window. Negative or zero pace is returned as-is — caller
    inspects confidence to decide whether to trust the number.

    Confidence: product of (sample-size factor) × (direction factor) ×
    (staleness factor). Each factor lives in [0, 1].
    """
    history = state_obj._pace_history
    if len(history) < 2:
        return None

    # Take the last N entries (or all if fewer)
    window = history[-LIVE_PACE_WINDOW_N:]
    n = len(window)

    first_ts, first_seg = window[0]
    last_ts, last_seg = window[-1]

    time_span = last_ts - first_ts
    if time_span <= 0:
        # All entries at the same ts — degenerate. Cannot ground a rate.
        return None

    seg_span = last_seg - first_seg
    pace = seg_span / time_span

    # Sample-size factor: 5 entries (the SHOW_START_MIN_MATCHES threshold)
    # is enough to trust at full weight — that's what anchors the show in
    # the first place. Below 5 entries, scale linearly from 0.3 (n=2) to
    # 1.0 (n≥5). Above 5 stays at 1.0 (no extra credit for a longer window).
    LIVE_PACE_FULL_TRUST_N = 5
    if n >= LIVE_PACE_FULL_TRUST_N:
        sample_factor = 1.0
    else:
        sample_factor = 0.3 + 0.7 * ((n - 2) / (LIVE_PACE_FULL_TRUST_N - 2))

    # Direction factor: 1.0 if all transitions are non-decreasing.
    # Any backward step or zero-progress over the full window → low.
    monotonic = True
    for i in range(1, n):
        if window[i][1] < window[i - 1][1]:
            monotonic = False
            break
    if not monotonic:
        direction_factor = 0.1  # never extrapolate from a non-monotonic window
    elif seg_span <= 0:
        # Monotonic but no progress (matcher pinned to one seg) — pace is 0,
        # extrapolation is meaningless. Low confidence.
        direction_factor = 0.2
    else:
        direction_factor = 1.0

    # Staleness factor: decays from 1.0 (last match very recent) to FLOOR
    # (last match very stale). Linear in between.
    staleness_age = now - last_ts
    if staleness_age <= LIVE_PACE_STALENESS_FRESH_S:
        staleness_factor = 1.0
    elif staleness_age >= LIVE_PACE_STALENESS_FULL_S:
        staleness_factor = LIVE_PACE_STALENESS_FLOOR
    else:
        # Linear decay between FRESH_S and FULL_S
        decay_span = LIVE_PACE_STALENESS_FULL_S - LIVE_PACE_STALENESS_FRESH_S
        decay_progress = (staleness_age - LIVE_PACE_STALENESS_FRESH_S) / decay_span
        staleness_factor = 1.0 - decay_progress * (1.0 - LIVE_PACE_STALENESS_FLOOR)

    confidence = sample_factor * direction_factor * staleness_factor
    confidence = max(0.0, min(1.0, confidence))

    return (pace, confidence)


# ── Empirical pace table (Step 5b, 2026-05-05) ───────────────────
# When the live pace estimator (Step 4) returns None or low confidence
# (typically because the matcher has been stuck long enough that the
# pace history's last entry has aged past the staleness window), we
# fall back to an empirical pace table built from past show logs by
# `build_pace_table.py`. The table maps seg_idx → median elapsed-since-
# show-start across past shows, capturing the actor's per-scene pace
# variations that a linear/live estimate misses (e.g., Thénardier
# multi-voice scenes are slower than narrator monologue).
#
# Two helpers here:
#   - _load_pace_table(path): startup loader, graceful degrade if file
#     absent/malformed
#   - _compute_empirical_expected_seg(table, elapsed_s): inverse lookup —
#     given elapsed-seconds, find the seg_idx whose median elapsed-time
#     is closest. Robust to per-seg jitter (1-3s non-monotonic deltas
#     are common; consuming via closest-match avoids issues with a
#     forward seg→time lookup).


# ── T1.5 rerank debug observability (Phase 3, 2026-05-11) ───────
# When CFG['t1_rerank_debug_log'] is on, every rerank call emits:
#   1. ONE compact human-readable log line summarising the call
#   2. ONE JSONL row to logs/rerank_debug_<session>.jsonl with the full
#      per-candidate breakdown (T1 score, closeness multiplier, BGE
#      multiplier, final fused score, winner-changed flag)
#
# Output volume budget: at default streak_gate=3, BGE fires roughly
# every 5-10 NO_MATCH chunks. Over a 2h replay that's ~900 calls. The
# JSONL file ends up ~500 KB-2 MB. The console log ends up ~900 lines
# (negligible vs the existing per-chunk MATCH/NO MATCH stream).
#
# The flag is OFF by default — production never logs this.


def _make_rerank_debug_callback(state_obj):
    """Build a closure that logs a rerank call's full breakdown.

    Returns a callable suitable for `t1_rerank.rerank_candidates`'s
    `debug_callback=` argument. The callback emits:
      - a single INFO log line (compact summary)
      - a JSON line to state._rerank_debug_jsonl (lazy-opened) for
        post-hoc analysis via tools/eval/.

    Safe to call frequently — file handle is reused across calls and
    flushed per-line so partial dumps survive a crash.
    """
    import json as _json

    def cb(payload: dict):
        try:
            # Compact summary line (always emitted when the flag is on).
            candidates = payload.get("candidates") or []
            top = candidates[0] if candidates else {}
            n = payload.get("n_candidates", 0)
            t1_w = payload.get("t1_winner_seg")
            new_w = payload.get("rerank_winner_seg")
            changed = "CHANGED" if payload.get("winner_changed") else "same"
            mode = "C+BGE" if payload.get("use_bge") else (
                "C-only" if payload.get("use_closeness") else "no-op"
            )
            exp = payload.get("expected_seg")
            log.info(
                f"RERANK [{mode}] n={n} t1_top=seg{t1_w} -> seg{new_w} ({changed}) "
                f"expected=seg{exp} top_final={top.get('final_score', 0.0):.3f} "
                f"top_t1={top.get('t1_score', 0.0):.3f} top_close={top.get('closeness_mult', 1.0):.2f} "
                f"top_bge={top.get('bge_mult', 1.0):.2f}"
            )
            # JSONL dump (lazy-init the handle on first call).
            if not hasattr(state_obj, "_rerank_debug_jsonl") or state_obj._rerank_debug_jsonl is None:
                # Try to write next to the session log; fall back to /tmp.
                try:
                    session_id = getattr(state_obj, "_cockpit_session_id", None) or "default"
                    log_dir = BASE_DIR / "logs"
                    log_dir.mkdir(parents=True, exist_ok=True)
                    path = log_dir / f"rerank_debug_{session_id}.jsonl"
                    state_obj._rerank_debug_jsonl = open(path, "a", buffering=1)
                    log.info(f"RERANK debug JSONL -> {path}")
                except Exception as _e:
                    log.warning(f"RERANK debug JSONL init failed: {_e}")
                    state_obj._rerank_debug_jsonl = False
            if state_obj._rerank_debug_jsonl:
                try:
                    state_obj._rerank_debug_jsonl.write(_json.dumps(payload) + "\n")
                except Exception:
                    pass
        except Exception as _e:  # noqa: BLE001
            # Never let observability crash the matcher.
            log.warning(f"RERANK debug callback failed (non-fatal): {_e}")

    return cb


def _load_pace_table(path) -> Optional[dict]:
    """Load and validate a pace_table.json. Returns dict[int, float]
    (seg_idx → median elapsed-seconds), or None if the file is missing,
    malformed, or has an empty pace_table.

    Caller is responsible for assigning the result to state._pace_table.
    """
    p = Path(path) if not isinstance(path, Path) else path
    if not p.exists():
        return None
    try:
        raw = p.read_text(encoding="utf-8")
        if not raw.strip():
            return None
        data = json.loads(raw)
    except (OSError, json.JSONDecodeError):
        return None

    table = data.get("pace_table") if isinstance(data, dict) else None
    if not table or not isinstance(table, dict):
        return None

    # Convert string keys → int, values → float. Skip entries that fail.
    out: dict[int, float] = {}
    for k, v in table.items():
        try:
            out[int(k)] = float(v)
        except (TypeError, ValueError):
            continue
    if not out:
        return None
    return out


def _empirical_expected_with_anchor(state_obj, now: float) -> Optional[int]:
    """Compute the empirical expected_seg using the latest match anchor
    (Joris 2026-05-06 re-anchor logic).

    If a recent match has set _projection_anchor_at / _projection_anchor_seg,
    shift the empirical curve so anchor_seg sits at anchor_at. Otherwise
    fall back to the show_started_at origin (legacy behavior).

    Returns None if no pace_table is loaded.
    """
    pace_table = getattr(state_obj, "_pace_table", None)
    if not pace_table:
        return None
    anchor_at = getattr(state_obj, "_projection_anchor_at", None)
    anchor_seg = getattr(state_obj, "_projection_anchor_seg", None)
    if anchor_at is not None and anchor_seg is not None:
        # Re-anchored: pace_table[anchor_seg] is what the empirical curve
        # says about that seg's elapsed-from-start. We pretend the
        # actor was at anchor_seg at anchor_at, then advance from there.
        anchor_table_elapsed = pace_table.get(
            anchor_seg,
            # If the exact seg isn't in the (sparse) table, find closest
            pace_table[min(pace_table.keys(),
                            key=lambda s: abs(s - anchor_seg))],
        )
        elapsed_since_anchor = now - anchor_at
        target_elapsed = anchor_table_elapsed + elapsed_since_anchor
        return _compute_empirical_expected_seg(pace_table, target_elapsed)
    # Fallback: original show_started_at-based projection
    if state_obj.show_started_at is not None:
        elapsed = now - state_obj.show_started_at
        return _compute_empirical_expected_seg(pace_table, elapsed)
    return None


# ── Silence-freeze drift defense (2026-05-10, Joris) ─────────────
# Live-pace projection is purely linear: `anchor_seg + elapsed × pace`.
# That works for steady dialogue but DRIFTS during musical interludes
# and pauses (the actor isn't speaking, so wall-clock × pace = wrong).
#
# First attempt was `min(live, empirical)` — useful when pace_table
# accurately encodes a music gap, but pace_table is averaged across
# past shows and gets the gap duration wrong for any specific show
# (seg 3 → 4 was 5s in some shows, 32s in others — averaged to 10s).
#
# Right rule: when no speech is being heard, freeze the cursor at the
# last successful match. Don't trust any pace projection during silence.
# Speech detection comes from StreamingAudioPipeline updating
# state._last_speech_ts on every is_speech audio block.
#
# When speech resumes, the clamp releases and live-pace can advance
# the cursor normally. The grace window (SILENCE_FREEZE_GRACE_S) is
# small enough that natural inter-phrase gaps (~0.5-1s) don't trigger
# a freeze — only sustained music or scene-change silences do.
#
# Pure helper. Falls through to live unchanged when:
#   - state has no projection anchor (no match yet)
#   - state._last_speech_ts is 0.0 (no speech ever detected)
#   - audio is currently active (now - last_speech_ts < grace)
SILENCE_FREEZE_GRACE_S = 1.5  # how long after last speech to freeze
                              # — typical inter-phrase gap is <1s


def _clamp_during_silence(state_obj, now: float,
                            live_seg_raw: float) -> float:
    """Freeze expected_seg at last anchor when no speech is being heard.

    Returns min(live_seg_raw, anchor_seg) when:
      - a projection anchor exists, AND
      - speech has been detected at some point, AND
      - the last detected speech was > SILENCE_FREEZE_GRACE_S ago.

    Otherwise returns live_seg_raw unchanged. The semantics: cursor
    advances forward only while actor is actively speaking; during
    sustained silence (music, scene break, pause), cursor freezes at
    the last confirmed position rather than drifting on linear pace.
    """
    anchor_seg = getattr(state_obj, "_projection_anchor_seg", None)
    if anchor_seg is None:
        return live_seg_raw
    last_speech_ts = float(getattr(state_obj, "_last_speech_ts", 0.0) or 0.0)
    if last_speech_ts <= 0.0:
        return live_seg_raw  # no speech ever heard yet — let live drive
    silence_age = now - last_speech_ts
    if silence_age <= SILENCE_FREEZE_GRACE_S:
        return live_seg_raw  # speech still active (or just was)
    # In silence — freeze at anchor (don't go backward if live happens
    # to be smaller, which is rare but possible right after a re-anchor).
    return min(live_seg_raw, float(anchor_seg))


def _compute_empirical_expected_seg(pace_table: dict, elapsed_s: float
                                      ) -> Optional[int]:
    """Inverse lookup: given seconds-since-show-start, return the seg_idx
    whose median-elapsed-time is closest to elapsed_s.

    Returns None if pace_table is empty. Defensive about negative
    elapsed (returns the earliest seg). Beyond the table's range,
    returns the latest seg (the show is past its known pace data).

    On ties (two segs equidistant from elapsed_s), returns the lower
    seg_idx — we'd rather extrapolate slightly behind than ahead.
    """
    if not pace_table:
        return None
    if elapsed_s < 0:
        elapsed_s = 0.0

    best_seg: Optional[int] = None
    best_delta = float("inf")
    for seg_idx, t in pace_table.items():
        delta = abs(t - elapsed_s)
        if delta < best_delta:
            best_delta = delta
            best_seg = seg_idx
        elif delta == best_delta and best_seg is not None and seg_idx < best_seg:
            best_seg = seg_idx
    return best_seg


# ── Operator UI helper (Step 6, 2026-05-05) ──────────────────────
# Pure helper consumed by the periodic main-loop broadcast that pushes
# the "expected position" indicator + rescue stats to the operator panel.
#
# Shape of the returned dict (or None if there's no anchor yet):
#   {
#     "expected_seg": int | None,       # where the actor should be
#     "pace_source": "live" | "empirical" | None,
#     "confidence": float in [0, 1],
#     "rescue_count": int,              # cumulative rescue fires
#     "last_rescue_age_s": float | None,  # seconds since last rescue, None if never
#   }
#
# The helper mirrors try_emergency_rescue's gate-4 logic (live first,
# empirical fallback) but does NOT mutate any state. Called every ~2s
# from the main loop; even at zero matches it provides a stable UI
# update so the operator can see "where the actor should be".


def _compute_expected_for_broadcast(state_obj, now: float) -> Optional[dict]:
    """Compute the expected-position payload for the operator UI.

    Pure: does NOT mutate state. Returns None when neither a show
    anchor nor a projection anchor is available — the UI then shows
    "Expected: --". Once EITHER show_started_at OR _projection_anchor_at
    is set (the latter happens automatically on the first match), we
    can produce a meaningful expected_seg.

    When the anchor exists but neither live nor empirical pace can
    ground a rate, returns a dict with `pace_source=None` and
    `confidence=0.0` so the UI can still render the rescue stats and
    a graceful "Expected: --" placeholder.
    """
    # Gate 1: at least one anchor must exist. show_started_at lets us
    # use live-pace projection (needs an origin); _projection_anchor_at
    # lets us use the empirical re-anchored projection. Either is fine.
    has_show_anchor = (state_obj.show_started_at is not None
                       and state_obj.show_start_seg is not None)
    has_projection_anchor = (
        getattr(state_obj, "_projection_anchor_at", None) is not None
        and getattr(state_obj, "_projection_anchor_seg", None) is not None
    )
    if not has_show_anchor and not has_projection_anchor:
        return None

    # Rescue stats (always populated)
    last_age: Optional[float] = None
    if state_obj._last_emergency_rescue_at is not None:
        last_age = max(0.0, now - state_obj._last_emergency_rescue_at)

    # Try live pace first (same priority as try_emergency_rescue), but
    # only if we have a show anchor (live pace projection needs an
    # origin segment + origin time). Skip live and go straight to
    # empirical+anchor when only the projection anchor is set.
    expected_seg: Optional[int] = None
    pace_source: Optional[str] = None
    confidence = 0.0
    pace_result = _compute_live_pace(state_obj, now) if has_show_anchor else None

    if pace_result is not None and pace_result[1] >= EMERGENCY_MIN_CONF:
        pace, live_conf = pace_result
        # Use the projection anchor when one is set (latest match) —
        # otherwise fall back to show_started_at + show_start_seg.
        # Without this, after a forward leap (e.g., matched seg N+4),
        # the projection kept advancing from the ORIGINAL show start
        # and the operator's "expected_seg" indicator drifted from
        # reality. Joris reported this exactly.
        if has_projection_anchor:
            anchor_at = state_obj._projection_anchor_at
            anchor_seg = state_obj._projection_anchor_seg
            elapsed = now - anchor_at
            raw = anchor_seg + elapsed * pace
        else:
            elapsed = now - state_obj.show_started_at
            raw = state_obj.show_start_seg + elapsed * pace
        # Silence-freeze defense (2026-05-10): freeze projection at
        # anchor when no speech is being heard. Music interludes, scene
        # transitions, and long pauses all stop advancing the cursor.
        raw = _clamp_during_silence(state_obj, now, raw)
        n_segs = len(state_obj.segments) if state_obj.segments else 0
        if n_segs > 0:
            expected_seg = int(round(raw))
            expected_seg = max(0, min(n_segs - 1, expected_seg))
        pace_source = "live"
        confidence = live_conf
    else:
        # Fall back to empirical (uses re-anchor when available)
        seg = _empirical_expected_with_anchor(state_obj, now)
        if seg is not None:
            # Silence-freeze defense (2026-05-10): same clamp as the
            # live-pace branch above. Without this, empirical's linear
            # advance drives expected_seg forward through music/pauses
            # once live-pace confidence has decayed (~38s post-match).
            # Joris reported the cursor still moving during silence
            # because the broadcast had fallen back to empirical.
            seg_clamped = _clamp_during_silence(state_obj, now, float(seg))
            n_segs = len(state_obj.segments) if state_obj.segments else 0
            if n_segs > 0:
                expected_seg = int(round(seg_clamped))
                expected_seg = max(0, min(n_segs - 1, expected_seg))
            else:
                expected_seg = int(round(seg_clamped))
            pace_source = "empirical"
            confidence = EMERGENCY_EMPIRICAL_CONF

    return {
        "expected_seg": expected_seg,
        "pace_source": pace_source,
        "confidence": float(confidence),
        "rescue_count": int(state_obj._emergency_rescue_count),
        "last_rescue_age_s": last_age,
    }


# ── Cockpit Mini v1 — minimalist operator panel payload ──────────
# Spec: COCKPIT_MINI_V1_SPEC.md (section "Backend changes").
#
# The new /cockpit-mini page shows two charts (matcher confidence,
# inverted; forward reach, normal) plus a current-line block and a single
# GO TO CURRENT button. It reads from the same WS broadcast as the
# existing operator page; the helper below is what populates the new
# fields on every periodic broadcast tick.
#
# All values are FLOOR thresholds / tier widths — i.e., what the matcher
# is currently demanding / scanning at the active anchor. We deliberately
# do NOT compute the per-candidate adaptive_match_threshold ramp here:
# that's per-segment and confusing in a chart. Floor is what tells the
# operator "matches must score AT LEAST this to be accepted at the
# current tier."
#
# Returned dict (per spec):
#   ts                 — monotonic timestamp passed in
#   min_confidence_now — float, tier-floor threshold
#                        T1: CFG["match_threshold"]
#                        T2: T2_BASE (at-anchor; far candidates pay the
#                            Change C distance ramp toward T2_FAR_CAP)
#                        T3: T3_BASE (at-anchor; ramps toward T3_FAR_CAP)
#   forward_reach_now  — int, segs ahead of the active anchor
#                        T1: CFG["match_window_forward"]
#                        T2: dynamic_tier2_max_skip(state)
#                        T3: forward bound from dynamic_tier3_bounds(state)
#   tier               — "tier1" | "tier2" | "tier3"
#   current_seg        — int, state.current_pos
#   expected_seg       — int | None, derived from compute_search_overlay
#                        (None when there's no anchor yet)
#   matched_recently   — bool, True if last_match_ts is within
#                        sliding_window_s of `now` (~1.5s — the ASR
#                        tick cadence). Used by the frontend to draw
#                        tight match dots on the confidence chart.
#
# Pure: does NOT mutate state. Called once per WS broadcast tick; merged
# into the existing operator broadcast alongside _compute_expected_for_broadcast.


# ── Cockpit Mini v2 — forecast primitives ────────────────────────
# Spec: COCKPIT_MINI_V1_SPEC.md (v2 section "Forecast Extrapolation").
#
# Joris's architecture call: B — server ships static primitives once
# per broadcast tick, client extrapolates at UI render rate (4Hz).
# The two helpers below are the only new server-side machinery the
# v2 frontend needs:
#   • `_record_no_match_tick(state, ts)` — append-and-trim helper
#     called at every site that does `state.no_match_count += 1`.
#     Maintains the 30-entry rolling history of cascade-tick timestamps.
#   • `_compute_tick_estimate_s(state, now)` — pure helper that
#     returns the estimated seconds-per-cascade-tick. Bounded by
#     `sliding_hop_s` (CFG floor); falls back to that floor when
#     fewer than 3 ticks are available.
# Both are pure (the recorder mutates only the tracking field, never
# any other state) and never call into the matcher. They exist solely
# so the cockpit-mini client can map "5s ahead" → "+N cascade
# increments" with empirically-grounded timing.

NO_MATCH_TICK_HISTORY_CAP = 30  # rolling buffer length (~30s of cascade
                                # at typical sliding-hop pace)


def _record_no_match_tick(state_obj, ts: float) -> None:
    """Append `ts` to state._no_match_tick_history and trim to the cap.

    Called at every site that increments `state.no_match_count`. We keep
    the trim logic here (not at the call site) so adding new no_match
    sites in the future doesn't have to repeat it. Spec:
    COCKPIT_MINI_V1_SPEC.md (v2 section).
    """
    state_obj._no_match_tick_history.append(float(ts))
    if len(state_obj._no_match_tick_history) > NO_MATCH_TICK_HISTORY_CAP:
        # Slice instead of popleft — _no_match_tick_history is a plain
        # list (matches the existing _pace_history convention).
        state_obj._no_match_tick_history = (
            state_obj._no_match_tick_history[-NO_MATCH_TICK_HISTORY_CAP:]
        )


def _compute_tick_estimate_s(state_obj, now: float) -> float:
    """Estimate seconds per cascade tick from the recent no_match history.

    Pure helper. Returns:
      • `CFG["sliding_hop_s"]` when the history has fewer than 3 entries
        (we want at least 2 inter-tick intervals for a meaningful median;
        3 entries → 2 intervals). The floor also acts as the lower bound
        — even a tight cluster of recent ticks can never produce a
        forecast that ticks faster than the matcher's own hop cadence.
      • `max(sliding_hop_s, median(diffs))` otherwise.

    Spec: COCKPIT_MINI_V1_SPEC.md (v2 section "Backend changes").
    The `now` argument is accepted for API symmetry with
    `compute_cockpit_mini_payload`; we don't actually need it here
    (median is over diffs, not ages), but keeping it makes the call
    site uniform and lets future tuning (e.g. dropping ticks older
    than 30s of wallclock) hook in without changing signatures.
    """
    floor = float(CFG.get("sliding_hop_s", 0.6))
    history = state_obj._no_match_tick_history or []
    # Need at least 3 entries (2 intervals) to compute a median.
    if len(history) < 3:
        return floor
    # Build inter-tick intervals from the most recent run of ticks.
    diffs = [history[i] - history[i - 1] for i in range(1, len(history))]
    if not diffs:
        return floor
    try:
        med = float(statistics.median(diffs))
    except statistics.StatisticsError:
        return floor
    if med <= 0.0:
        return floor
    return max(floor, med)


def compute_cockpit_mini_payload(state_obj, now: float) -> dict:
    """Compute the per-tick payload for the /cockpit-mini operator page.

    Pure helper: does NOT mutate state. See block comment above for the
    rationale and field-by-field semantics. Spec:
    COCKPIT_MINI_V1_SPEC.md (section "Backend changes").

    The tier detection mirrors compute_search_overlay so the floor /
    reach values stay consistent with the search overlay the existing
    operator panel renders. expected_seg is sourced from
    compute_search_overlay's output (when available) so the frontend's
    "GO TO CURRENT" button targets the same segment the matcher itself
    is scanning toward.
    """
    # Tier detection — mirror compute_search_overlay's gate logic.
    streak = int(state_obj.no_match_count)
    tier2_gate = int(CFG.get("tier2_min_no_match_streak", 3))

    if streak < tier2_gate:
        tier = "tier1"
        min_confidence = float(CFG.get("match_threshold", 0.50))
        forward_reach = int(CFG.get("match_window_forward", 15))
    elif streak < EMERGENCY_THRESHOLD:
        tier = "tier2"
        # Floor = T2_BASE (the lowest threshold any candidate can be held
        # to — achieved at-anchor with the Change C distance ramp). Was
        # emb_tier2.TIER2_THRESHOLD (0.72, the OLD flat threshold).
        #
        # Cascade decay (2026-05-11): mirror T1's anti_skip_floor shape on
        # the T2 floor so the cockpit reports the EFFECTIVE floor at the
        # current cascade depth (operator transparency). Gated by
        # tier_threshold_decay_enabled — when False, this is a no-op.
        min_confidence = float(temporal_decay_floor(T2_BASE, streak))
        forward_reach = int(dynamic_tier2_max_skip(state_obj))
    else:
        tier = "tier3"
        # Floor = T3_BASE (the at-anchor threshold; far candidates pay the
        # Change C distance ramp). T3_BASE == EMERGENCY_MATCH_THRESHOLD by
        # design — Change C only adds a far_cap, the at-anchor demand is
        # unchanged.
        #
        # Cascade decay (2026-05-11): same rationale as T2 above — the
        # cockpit reflects the actual cascade-adjusted floor.
        min_confidence = float(temporal_decay_floor(T3_BASE, streak))
        # dynamic_tier3_bounds returns (backward, forward); we want the
        # forward bound — that's "how far ahead of the anchor we'll scan".
        # Pass `now` so the pace-proportional halfwidth (Change B) sees
        # the same wallclock the rest of this helper is using.
        _, forward_reach = dynamic_tier3_bounds(state_obj, now)
        forward_reach = int(forward_reach)

    # expected_seg — Joris's call 2026-05-08: GOTO must work at ALL
    # tiers, not just T3. The button is the operator's override for "the
    # matcher is wrong, jump to where the actor SHOULD be" — that answer
    # comes from live/empirical pace projection at every tier, not just
    # when emergency rescue is active. The existing /operator panel
    # already shows this (its expected-position indicator runs on
    # _compute_expected_for_broadcast, which projects from live pace
    # + projection anchor in all tiers).
    #
    # Resolution order:
    #   1. _compute_expected_for_broadcast — pace-based projection,
    #      works in T1/T2/T3 once a match has anchored
    #   2. compute_search_overlay's expected_seg — only set in T3, but
    #      a sensible fallback if (1) returns None for some reason
    #   3. None — pre-anchor (no match yet); frontend should grey out
    #      the GOTO button in this case
    bcast = _compute_expected_for_broadcast(state_obj, now)
    expected_seg: Optional[int] = None
    if bcast is not None and bcast.get("expected_seg") is not None:
        expected_seg = bcast["expected_seg"]
    else:
        overlay = compute_search_overlay(state_obj, now=now)
        if overlay is not None and overlay.get("expected_seg") is not None:
            expected_seg = overlay["expected_seg"]

    # matched_recently: True if the last match was within the matcher's
    # SLIDING window (sliding_window_s, default 1.5s). Joris's call
    # 2026-05-08: a "match dot" on the chart should ping for the actual
    # ASR-tick cadence (~1.5s), not the longer chunk_duration_s buffer
    # (~4s). Otherwise dots linger on-screen long after the match landed
    # and the visual "matcher heartbeat" loses its tightness.
    recency_window = float(CFG.get("sliding_window_s", 1.5))
    last_ts = float(state_obj.last_match_ts or 0.0)
    matched_recently = last_ts > 0.0 and (now - last_ts) <= recency_window

    # seconds_since_last_match: wallclock seconds elapsed since the last
    # successful match, or None pre-anchor (last_match_ts==0). Surfaced
    # to the operator's GOTO widget (OPERATOR_PORT_V1_SPEC.md) so the
    # operator can see how long the matcher has been silent — a lagging
    # signal that complements the live tier/cascade indicators.
    # Spec: same field for the existing `/operator` page's GOTO widget.
    if last_ts > 0.0:
        seconds_since_last_match: Optional[float] = float(now - last_ts)
    else:
        seconds_since_last_match = None

    # v2 forecast primitives (spec: COCKPIT_MINI_V1_SPEC.md, v2 section).
    # These let the client extrapolate "what will min_confidence_now and
    # forward_reach_now be in N seconds if no match arrives?" — see
    # `projectAtStreak` in cockpit-mini.html for the mirroring math.
    tick_estimate = _compute_tick_estimate_s(state_obj, now)

    return {
        "ts": float(now),
        "min_confidence_now": float(min_confidence),
        "forward_reach_now": int(forward_reach),
        "tier": tier,
        "current_seg": int(state_obj.current_pos),
        "expected_seg": expected_seg if expected_seg is None else int(expected_seg),
        "matched_recently": bool(matched_recently),
        "seconds_since_last_match": (
            None if seconds_since_last_match is None
            else float(seconds_since_last_match)
        ),
        # v2 — forecast primitives
        "no_match_count": int(state_obj.no_match_count),
        "tier2_gate": int(CFG.get("tier2_min_no_match_streak", 3)),
        "tier3_gate": int(EMERGENCY_THRESHOLD),
        "tick_estimate_s": float(tick_estimate),
    }


# ── Emergency rescue / Tier 3 (Step 5, 2026-05-05) ───────────────
# Goal: when both Tier 1 (string matcher) AND Tier 2 (semantic, capped at
# TIER2_MAX_SKIP=6) have failed for many consecutive chunks, the actor has
# usually advanced beyond the matcher's reach. Use the live pace estimate
# (Step 4) anchored on show start (Step 3) to extrapolate "where should
# the actor be by now?" and run a wider semantic scan around that
# expected position. If a confident match is found, jump to it; otherwise
# leave state untouched and wait for the next cascade tick.
#
# Gates (ALL must pass to fire):
#   1. show_started_at is set (we have an anchor — usually true mid-show)
#   2. no_match_count >= EMERGENCY_THRESHOLD (deep cascade, not a normal miss)
#   3. Cooldown: now - _last_emergency_rescue_at >= EMERGENCY_COOLDOWN_S
#      (avoid thrash if the rescue itself doesn't unstick the matcher)
#   4. Live pace confidence >= EMERGENCY_MIN_CONF (we trust the rate enough
#      to extrapolate forward)
#   5. Tier 2 module is available (rescue uses semantic embeddings)
#
# On fire:
#   - Compute expected_seg, clamp to [0, len(segments)-1]
#   - Scan range [expected_seg - HALFWIDTH, expected_seg + HALFWIDTH]
#   - If a hit ≥ EMERGENCY_MATCH_THRESHOLD: increment counter, set
#     cooldown ts, return (idx, sim) — caller wires the broadcast
#   - If miss: return None, leave counter and cooldown untouched (so we
#     can retry on next cascade tick instead of waiting cooldown out)
#
# This function is the orchestrator. The actual scan is delegated to
# embeddings.tier2_match_in_range.

EMERGENCY_THRESHOLD = 25            # cascade depth that triggers rescue
EMERGENCY_MIN_CONF = 0.4            # min live-pace confidence to trust rate
EMERGENCY_MATCH_THRESHOLD = 0.55    # similarity threshold for accepting rescue
                                     # (kept as a baseline for the rescue
                                     # scan call; per-candidate distance
                                     # ramp is layered on top — see
                                     # T3_BASE / T3_FAR_CAP below).
EMERGENCY_COOLDOWN_S = 30.0         # min seconds between successful rescues
EMERGENCY_RANGE_HALFWIDTH = 30      # ± segs around expected_seg for scan range

# Matcher Tuning v1 — Change C: T2/T3 distance ramps (2026-05-08).
# Tier 2 and Tier 3 thresholds now scale with how far the candidate sits
# from the active anchor (current_pos for T2, expected_seg for T3). Near
# the anchor we accept lower-confidence matches; far from it we demand
# more — mirroring how `adaptive_match_threshold` already shapes T1.
# Spec: MATCHER_TUNING_V1_SPEC.md, "Change C — T2 and T3 distance ramps".
#
#   T2_BASE             — at-anchor threshold (was flat 0.72; relaxed)
#   T2_FAR_CAP          — far-edge threshold (tighter than the old flat)
#   T2_INSIDE_DISTANCE  — ≤ this many segs from current_pos uses base
#   T3_BASE             — at-expected_seg threshold (== old flat)
#   T3_FAR_CAP          — far-edge threshold for the wide rescue scan
#   T3_INSIDE_DISTANCE  — ≤ this many segs of expected_seg uses base
#
# The cockpit-mini's `min_confidence_now` reports the FLOOR of the active
# tier — i.e., the lowest possible threshold any candidate could be held
# to. With distance ramps, the FLOOR is the BASE value (achieved when the
# best candidate sits at the anchor); the FAR_CAP is reached only at the
# search window's edge. Frontend mock constants in cockpit-mini.html mirror
# these; update there too when changing values here.
T2_BASE = 0.55                       # was 0.65 (which was already lowered from
                                      # the original 0.72). 2026-05-09 skip>4
                                      # analysis: of 11 skip>4 events in run9,
                                      # 9 were Tier 3 rescues. Lowering T2_BASE
                                      # gives T2 more chances to catch mid-
                                      # cascade and break the streak before
                                      # T3 fires with a big skip. Offline
                                      # sweep showed T2 recall rises 40% → 59%
                                      # at this threshold.
T2_FAR_CAP = 0.78                    # tighter for far-skip Tier 2 matches
T2_INSIDE_DISTANCE = 5               # ≈ tier2_search_back; base inside this
T3_BASE = 0.55                       # == EMERGENCY_MATCH_THRESHOLD
T3_FAR_CAP = 0.70                    # tighter for far-jump rescues
T3_INSIDE_DISTANCE = 10              # base within ±10 segs of expected_seg
EMERGENCY_EMPIRICAL_CONF = 0.5      # confidence assigned when empirical
                                     # pace_table is used (Step 5b fallback).
                                     # Above EMERGENCY_MIN_CONF so the gate
                                     # fires; below 1.0 because empirical is
                                     # static historical data, not live.
# Defense-in-depth (2026-05-08, Joris): even with the projection-anchor fix
# above, cap the maximum forward jump from the last anchor so a runaway pace
# estimate or corrupt pace_table can never leap 200+ segments. At a typical
# theater pace of ~10 segs/min (0.17/s), a 60s lever arm = 10 segs. We pick
# 60 here as a generous ceiling — catches pathological projections (5×
# normal pace) while leaving room for genuinely fast scenes. If a leap
# beyond this is needed, the operator's manual GOTO is the correct path.
MAX_RESCUE_FORWARD_JUMP = 60        # max segments expected_seg can be ahead
                                     # of the last anchor (current_pos OR
                                     # _projection_anchor_seg, whichever is
                                     # higher — see clamping in
                                     # try_emergency_rescue).


# ── Dynamic search expansion (2026-05-05 evening) ─────────────────
# Per Joris's vision: the matcher's reach should grow segment-by-segment
# as the cascade deepens within a tier. Tier 2 max_skip and Tier 3
# halfwidth expand linearly past their respective gates. The cockpit
# overlay visualizes this expansion.
#
# Threshold scaling: inside the default ±match_window_forward, threshold
# stays at base (0.50). Beyond that, threshold ramps linearly to
# ADAPTIVE_THRESHOLD_FAR_CAP (0.70) at the maximum reach. Far matches
# need stronger evidence to be accepted.
ADAPTIVE_THRESHOLD_FAR_CAP = 0.70   # threshold at max far-reach


def dynamic_tier2_max_skip(state_obj) -> int:
    """Tier 2 max_skip = base when at the gate, grows segment-by-segment
    as cascade deepens past it. Plateaus at Tier 3 gate (Tier 3 takes
    over the role of "far rescue" past that point).

    Step 3 matcher reform (2026-05-11): base bumped from 6 → 15 (config).
    Rationale: per MATCHER_AUDIT_2026-05-10.md Joris's mental model
    expects T2 to reach 15 segs ahead by default; per
    MATCHER_BASELINE_METRICS.md the most common moderate-walk gap is
    7-9 segs, which the old base=6 could not cover. New base=15
    matches T1's match_window_forward, so T2 takes over with the same
    reach but a lower (decayed) acceptance bar. Growth shape is
    unchanged (+1/cascade tick past gate). With base=15 and the same
    cap (EMERGENCY_THRESHOLD - gate = 22), T2 plateaus at 15+22=37 by
    miss=25 — well-bounded; T3's expected_seg-anchored search owns the
    far-rescue role past that point. The adaptive_tier_threshold
    distance ramp (T2_INSIDE_DISTANCE=5 → far_cap at far=dyn_max_skip)
    still applies per-candidate, so candidates at distance 6-15 face
    a partially-ramped confidence bar (T2_BASE → T2_FAR_CAP=0.78)
    instead of being out of reach entirely.
    """
    base = int(CFG.get("tier2_max_skip", 15))
    gate = int(CFG.get("tier2_min_no_match_streak", 3))
    streak = int(state_obj.no_match_count)
    if streak <= gate:
        return base
    # EXPERIMENT (operator request, 2026-05-17): when `tier2_growth_enabled`
    # is False, freeze T2 forward reach at `base` regardless of cascade
    # depth. Default True preserves prior cascade-aware behavior.
    if not CFG.get("tier2_growth_enabled", True):
        return base
    # Cap growth at EMERGENCY_THRESHOLD - gate (after that, Tier 3 owns
    # the wider search; no point making Tier 2 compete)
    headroom = max(0, streak - gate)
    cap = max(0, EMERGENCY_THRESHOLD - gate)
    growth = min(headroom, cap)
    return base + growth


def dynamic_tier3_halfwidth(state_obj, now: Optional[float] = None) -> int:
    """Tier 3 halfwidth = base at the Emergency gate, grows past it.

    Two growth modes (Change B, MATCHER_TUNING_V1_SPEC.md, 2026-05-08):

    1. PACE-PROPORTIONAL (preferred): when live pace is available with
       confidence ≥ 0.3 AND a `last_match_ts` anchor exists, the
       halfwidth grows at `live_pace × 1.5` segs/sec from the moment
       cascade enters T3. The 1.5× factor ensures the actor stays
       inside the window even if pace fluctuates upward — Joris's
       framing: "tier 3 should look 1.5 more seconds ahead with every
       second passing, so we are sure the actor is always within tier 3
       window."

    2. FIXED FALLBACK: when live pace is unavailable / low-confidence
       OR `last_match_ts` is unset, fall back to the original formula
       `base + (streak - EMERGENCY_THRESHOLD)` — +1 per cascade tick.
       This preserves backward compatibility and keeps the matcher
       sane when grounding is impossible.

    Returns the SYMMETRIC halfwidth. For asymmetric Tier 3 (Joris confirmed
    2026-05-05 evening: search biased forward since actor doesn't go back),
    use dynamic_tier3_bounds() instead. This helper is kept for tests and
    backward-compatible callers; new code should prefer the asymmetric
    bounds.

    Parameters
    ----------
    state_obj : AppState
        Reads `no_match_count`, `last_match_ts`, `_pace_history`.
    now : float, optional
        Wallclock (`time.monotonic()`) anchor. Defaults to
        `time.monotonic()` when omitted — kept Optional so existing
        callers (and tests) that don't pass `now` continue to work and
        deterministically land in the fallback path when the state has
        no `last_match_ts`.
    """
    base = int(EMERGENCY_RANGE_HALFWIDTH)
    streak = int(state_obj.no_match_count)
    if streak <= EMERGENCY_THRESHOLD:
        return base

    # Fixed-rate fallback used when pace-proportional growth is
    # unavailable (no anchor / low-confidence pace / non-positive pace).
    fallback = base + (streak - EMERGENCY_THRESHOLD)

    last_match_ts = float(getattr(state_obj, "last_match_ts", 0.0) or 0.0)
    if last_match_ts <= 0:
        return fallback  # no anchor — cannot date "time in T3"

    if now is None:
        now = time.monotonic()

    pace_result = _compute_live_pace(state_obj, now)
    if pace_result is None or pace_result[1] < 0.3:
        return fallback  # low-confidence pace — fall back
    pace, _ = pace_result
    if pace <= 0:
        return fallback  # non-positive pace — fall back

    # Approximate seconds since cascade entered T3 territory.
    # Anchor on last_match_ts: that's when cascade started growing. The
    # T3 gate is reached after ~EMERGENCY_THRESHOLD × sliding_hop_s
    # seconds of cascade growth (≈ 25 × 0.6 = 15s).
    tier3_gate_s = EMERGENCY_THRESHOLD * float(CFG.get("sliding_hop_s", 0.6))
    time_in_t3 = max(0.0, (now - last_match_ts) - tier3_gate_s)
    growth_segs_per_sec = pace * 1.5
    growth = int(round(growth_segs_per_sec * time_in_t3))
    return base + growth


# Asymmetric Tier 3 (Joris confirmed 2026-05-05 evening): the actor
# never goes backward, so biasing the search window forward gives more
# headroom for the realistic case (matcher stuck behind, actor ahead).
# Default split: 25% backward, 75% forward. So at total width 60, that's
# 15 backward / 45 forward — the search is 3× wider on the forward side.
TIER3_BACKWARD_FRACTION = 0.25  # 25% of total range goes backward
TIER3_FORWARD_FRACTION = 0.75   # 75% goes forward


def dynamic_tier3_bounds(state_obj, now: Optional[float] = None) -> tuple[int, int]:
    """Asymmetric Tier 3 bounds. Returns (backward_halfwidth, forward_halfwidth).

    Total range = 2 × dynamic_tier3_halfwidth, split asymmetrically:
    25% backward, 75% forward. Rationale: the actor advances through
    the script, so the search should weight forward.

    Halfwidth growth is now pace-proportional (Change B, 2026-05-08) when
    live pace is available — see dynamic_tier3_halfwidth's docstring.

    At the Emergency gate (no growth): total=60, back=15, fwd=45.

    Parameters
    ----------
    state_obj : AppState
    now : float, optional
        Wallclock anchor for the pace-proportional formula. Forwarded
        as-is to dynamic_tier3_halfwidth (which defaults to
        `time.monotonic()` when None).
    """
    total = 2 * dynamic_tier3_halfwidth(state_obj, now)
    backward = int(round(total * TIER3_BACKWARD_FRACTION))
    forward = total - backward
    return (backward, forward)


def anti_skip_floor(skip_count: int, cascade: int) -> float:
    """Confidence floor for accepting a forward-skip match.

    v1.1 (2026-05-09 13:15): RESTORED skip>=11 hard-block at 1.01.
    The original Change A softening to 0.95-with-decay caused the
    Mac replay regression where seg=240 ("À jamais") matched at
    skip=11 conf=0.93 (cascade=5, floor decayed to 0.85), 11 segs
    AHEAD of the actor — destroyed the rest of the show. The operator's
    pre-Change-A live show correctly REJECTED that same candidate
    via the 1.01 hard-block, then let Tier 3 rescue catch up via
    pace projection (B3-rescue with skip=48 at 19:26:38). Cascade-
    depth decay still applies for skip 1-10 (the legitimate win).

    At cascade=0 (matcher healthy) the floor reproduces the OLD
    NORMAL-mode tiers — strict, to prevent spurious far-skip matches
    when the matcher is keeping up:

        skip 0:        0.0   (no skip → always accepted)
        skip 1-2:      0.55
        skip 3-5:      0.75
        skip 6-10:     0.85
        skip >= 11:    1.01  HARD BLOCK at all cascade depths
                              (Tier 3 rescue is the proper path for
                              skip>=11 — its pace projection guides
                              the recovery; lone Tier 1 hits at this
                              range are usually false positives.)

    For skip 1-10, as cascade grows from 0 to DECAY_FULL (20), the
    floor decays linearly toward SOFT_FLOOR (0.55). A cascade depth
    of 20 means the matcher has been stuck for ~20 sliding-hop ticks
    — at that point the actor has almost certainly moved on and we
    want to accept any reasonable mid-skip match to break out.

    Above DECAY_FULL the curve clamps; the floor never goes below
    SOFT_FLOOR (we still need SOME signal that this is a real match).
    skip>=11 NEVER decays — the hard-block is preserved.

    Note: the `after_goto` window has its own (separate) anti-skip
    logic — different intent, different shape. This helper covers
    only the steady-state matcher path.

    Parameters
    ----------
    skip_count : int
        Forward distance of the candidate match (seg - current_pos).
    cascade : int
        Current state.no_match_count — how many consecutive misses.

    Returns
    -------
    float
        Minimum confidence required for the match to be accepted.
    """
    if skip_count <= 0:
        return 0.0  # forward-only and current-pos matches always accepted
    if skip_count >= 11:
        # Hard-block (restored 2026-05-09). No decay path — Tier 3 rescue
        # is the only legitimate way to land a skip>=11 match.
        return 1.01
    SOFT_FLOOR = 0.55
    DECAY_FULL = 20.0
    # Cascade=0 base floors for skip 1-10
    if 1 <= skip_count <= 2:
        base = 0.55
    elif 3 <= skip_count <= 5:
        base = 0.75
    else:  # 6 <= skip_count <= 10
        base = 0.85
    if base <= SOFT_FLOOR:
        return base  # floor already at or below soft floor — no decay needed
    decay_progress = min(1.0, max(0.0, cascade / DECAY_FULL))
    return base + (SOFT_FLOOR - base) * decay_progress


def temporal_decay_floor(base_threshold: float, cascade: int,
                          decay_full: float = 20.0,
                          soft_floor: float = 0.50) -> float:
    """Cascade-driven decay of an acceptance threshold (2026-05-11).

    Mirrors the decay shape of `anti_skip_floor` (T1's per-skip-bucket
    floor) on a generic acceptance threshold. Intent: when the matcher
    has been stuck for many consecutive chunks, the actor has almost
    certainly moved on; the tier-2 and tier-3 acceptance floors should
    relax with cascade depth so a reasonable mid/far candidate can
    break the streak. Without this, T1's floor decays but T2 and T3
    remain flat — the matcher becomes MORE selective at higher tiers
    in long-stuck situations, which is backwards.

    Shape:
        cascade <= 0           → base_threshold (unchanged)
        0 < cascade < decay_full → linear interpolation
        cascade >= decay_full  → soft_floor (clamped)

    If `base_threshold <= soft_floor`, returns base unchanged (no decay
    needed — we never RAISE a threshold).

    Parameters
    ----------
    base_threshold : float
        The at-cascade-zero acceptance threshold (T2_BASE / T3_BASE).
    cascade : int
        state.no_match_count — consecutive missed sliding-hop ticks.
    decay_full : float, optional
        Cascade depth at which the floor saturates at soft_floor.
        Default 20 matches `anti_skip_floor`'s DECAY_FULL.
    soft_floor : float, optional
        Lower asymptote of the curve. Default 0.50 — below the
        anti_skip_floor's 0.55 because T2/T3 already have a per-
        candidate distance ramp layered on top (cheap "near anchor"
        candidates pay the base, far candidates pay the FAR_CAP via
        `adaptive_tier_threshold`); the floor here is only the
        absolute lower bound for the AT-ANCHOR candidate.

    Returns
    -------
    float
        The cascade-adjusted acceptance threshold.

    Notes
    -----
    Gated by CFG['tier_threshold_decay_enabled']. When the flag is
    False the helper short-circuits to `base_threshold` (no-op), so
    we can A/B-compare decayed vs. flat behavior in replays.
    """
    # Feature flag: when disabled, behave as the old flat threshold.
    if not bool(CFG.get("tier_threshold_decay_enabled", True)):
        return base_threshold
    if base_threshold <= soft_floor:
        return base_threshold
    if cascade <= 0:
        return base_threshold
    decay_progress = min(1.0, max(0.0, cascade / float(decay_full)))
    return base_threshold + (soft_floor - base_threshold) * decay_progress


def adaptive_match_threshold(base: float, distance: int,
                              far_distance: int) -> float:
    """Scale the match threshold based on how far the candidate is
    from current_pos. Inside the default forward window (typ. 15),
    return the base threshold. Beyond that, ramp linearly toward
    ADAPTIVE_THRESHOLD_FAR_CAP at far_distance.

    Negative distances (backward) treated as 0 (use base).

    Parameters
    ----------
    base : float
        Configured Tier 1 base threshold (typ. 0.50)
    distance : int
        |seg_idx - current_pos| — how far the candidate is from the
        matcher's current view
    far_distance : int
        The maximum reach we'd ever consider (typ. EMERGENCY_THRESHOLD +
        EMERGENCY_RANGE_HALFWIDTH or similar). Threshold caps at FAR_CAP
        when distance >= far_distance.
    """
    inside = int(CFG.get("match_window_forward", 15))
    if distance <= inside or distance < 0:
        return base
    if far_distance <= inside:
        return base
    if distance >= far_distance:
        return ADAPTIVE_THRESHOLD_FAR_CAP
    # Linear interpolation
    progress = (distance - inside) / (far_distance - inside)
    return base + progress * (ADAPTIVE_THRESHOLD_FAR_CAP - base)


def adaptive_tier_threshold(base: float, far_cap: float, distance: int,
                              inside: int, far: int) -> float:
    """Generic distance-ramp threshold for Tier 2 and Tier 3.

    Same shape as `adaptive_match_threshold` but with explicit
    `far_cap` and `inside` parameters (T1 reads those from CFG; T2/T3
    use the module-level T2_*/T3_* constants).

    Distance is the |seg_idx - anchor| of the candidate. Inside the
    `inside` window, the base threshold applies. Beyond `inside`, the
    threshold ramps linearly toward `far_cap` at `far`.

    Negative distances (backward of the anchor) treat as 0 — backward
    matches are inherently constrained by the anchor's own backward
    bound, no extra penalty.

    Edge cases:
      - far <= inside: degenerate window, return base (no ramp).
      - distance >= far: saturate at far_cap.
    """
    if distance <= inside or distance < 0:
        return base
    if far <= inside:
        return base
    if distance >= far:
        return far_cap
    progress = (distance - inside) / (far - inside)
    return base + progress * (far_cap - base)


def compute_search_overlay(state_obj, now: Optional[float] = None
                             ) -> Optional[dict]:
    """Compute the cockpit's search-window overlay payload.

    Returns a dict describing the matcher's CURRENT search range:
      {
        "tier": "tier1" | "tier2" | "tier3",
        "anchor": "current_pos" | "expected_seg",
        "lower": int,   # inclusive lower bound (clamped to segments)
        "upper": int,   # inclusive upper bound (clamped to segments)
        "no_match_count": int,
        "expected_seg": Optional[int],  # only when anchor == expected_seg
      }

    None is returned if no segments are loaded (degenerate).

    Logic:
      - no_match_count <= tier2_gate-1: Tier 1 — anchor on current_pos,
        bounds = current_pos ± [match_window_backward, match_window_forward]
      - tier2_gate <= no_match_count < EMERGENCY_THRESHOLD: Tier 2 —
        anchor on current_pos, bounds = current_pos ± [tier2_search_back,
        tier2_search_forward + dynamic_growth]
      - no_match_count >= EMERGENCY_THRESHOLD: Tier 3 — anchor on
        expected_seg (time-derived), bounds = expected_seg ±
        dynamic_tier3_halfwidth
    """
    n_segs = len(state_obj.segments) if state_obj.segments else 0
    if n_segs == 0:
        return None

    streak = int(state_obj.no_match_count)
    tier2_gate = int(CFG.get("tier2_min_no_match_streak", 3))
    current_pos = int(state_obj.current_pos)

    if streak < tier2_gate:
        # Tier 1
        fwd = int(CFG.get("match_window_forward", 15))
        bwd = int(CFG.get("match_window_backward", 3))
        lower = max(0, current_pos - bwd)
        upper = min(n_segs - 1, current_pos + fwd)
        return {
            "tier": "tier1",
            "anchor": "current_pos",
            "lower": lower,
            "upper": upper,
            "no_match_count": streak,
            "expected_seg": None,
        }

    if streak < EMERGENCY_THRESHOLD:
        # Tier 2 — same anchor, wider window + dynamic growth
        # Use the standard Tier 2 search bounds (these match
        # embeddings.tier2_match defaults: search_forward=25, backward=5)
        # plus the dynamic growth past the gate.
        # The dynamic_tier2_max_skip is what the rescue actually uses
        # to filter; the search_forward should grow in step.
        max_skip = dynamic_tier2_max_skip(state_obj)
        # Tier 2's underlying scan looks ±25 forward / ±5 back, then
        # filters results past max_skip. The visible overlay reflects
        # the EFFECTIVE reach = max_skip ahead of current_pos.
        lower = max(0, current_pos - 5)
        upper = min(n_segs - 1, current_pos + max(max_skip, 25))
        return {
            "tier": "tier2",
            "anchor": "current_pos",
            "lower": lower,
            "upper": upper,
            "no_match_count": streak,
            "expected_seg": None,
        }

    # Tier 3 — anchored on expected_seg from the live or empirical pace
    # If we can't compute expected_seg (no anchor / no pace), fall back
    # to current_pos as anchor so the overlay still renders something
    # sensible.
    expected_seg: Optional[int] = None
    _now = now or time.monotonic()
    pace_result = _compute_live_pace(state_obj, _now)
    has_proj_anchor = (
        getattr(state_obj, "_projection_anchor_at", None) is not None
        and getattr(state_obj, "_projection_anchor_seg", None) is not None
    )
    has_show_anchor = (state_obj.show_started_at is not None
                       and state_obj.show_start_seg is not None)
    if has_proj_anchor or has_show_anchor:
        if pace_result is not None and pace_result[1] >= EMERGENCY_MIN_CONF:
            pace = pace_result[0]
            # Prefer the projection anchor (latest match) over show_start_seg
            # so the overlay tracks reality after each forward leap.
            if has_proj_anchor:
                elapsed = _now - state_obj._projection_anchor_at
                raw = state_obj._projection_anchor_seg + elapsed * pace
            else:
                elapsed = _now - state_obj.show_started_at
                raw = state_obj.show_start_seg + elapsed * pace
            expected_seg = int(round(raw))
        else:
            # Empirical fallback uses the re-anchor when available
            expected_seg = _empirical_expected_with_anchor(state_obj, _now)

    backward, forward = dynamic_tier3_bounds(state_obj, _now)
    if expected_seg is None:
        # Fallback: anchor on current_pos with Tier 3's reach
        anchor_value = current_pos
        anchor_label = "current_pos"
    else:
        expected_seg = max(0, min(n_segs - 1, int(expected_seg)))
        anchor_value = expected_seg
        anchor_label = "expected_seg"

    # Asymmetric: backward bound smaller than forward (actor advances)
    lower = max(0, anchor_value - backward)
    upper = min(n_segs - 1, anchor_value + forward)
    return {
        "tier": "tier3",
        "anchor": anchor_label,
        "lower": lower,
        "upper": upper,
        "no_match_count": streak,
        "expected_seg": expected_seg,
    }


def try_emergency_rescue(state_obj, transcription: str, now: float
                         ) -> Optional[tuple[int, float]]:
    """Attempt an emergency rescue. Returns (idx, similarity) on success,
    None otherwise.

    On success, mutates state_obj:
      - state_obj._emergency_rescue_count is incremented
      - state_obj._last_emergency_rescue_at is set to `now`
    On failure: no state mutation (so next cascade tick can retry without
    waiting out the cooldown).

    The CALLER is responsible for the post-rescue actions:
      - mark intermediate segs as spoken
      - advance state.current_pos
      - reset state.no_match_count + state.last_match_ts
      - broadcast the subtitle (mode='B3')
      - append a log entry
    Splitting concerns this way keeps the function pure-ish (only
    bookkeeping mutations) and easily testable.
    """
    # Gate 1: anchor exists
    if state_obj.show_started_at is None or state_obj.show_start_seg is None:
        return None
    # Gate 2: deep cascade. Tier-isolation experiment: when CFG override is
    # set, use it instead of EMERGENCY_THRESHOLD (allows T3 to fire every
    # chunk in t3-only isolation mode).
    _eff_threshold = int(CFG.get("emergency_threshold_override", EMERGENCY_THRESHOLD))
    if state_obj.no_match_count < _eff_threshold:
        return None
    # Gate 3: cooldown. Tier-isolation: skip cooldown in t3-only mode.
    if CFG.get("tier_isolation_mode", "none") != "t3":
        last = state_obj._last_emergency_rescue_at
        if last is not None and (now - last) < EMERGENCY_COOLDOWN_S:
            return None
    # Gate 4: pace source — try live first, fall back to empirical.
    # Live pace is preferred when available (it adapts to THIS evening's
    # acting tempo); empirical is used when the cascade has aged out the
    # live history. Empirical is a per-segment historical median (see
    # Step 5b: build_pace_table.py + _compute_empirical_expected_seg).
    pace_source = None
    expected_seg_raw: Optional[float] = None
    confidence: Optional[float] = None

    pace_result = _compute_live_pace(state_obj, now)
    if pace_result is not None and pace_result[1] >= EMERGENCY_MIN_CONF:
        pace, live_conf = pace_result
        # FIX (2026-05-08, Joris): anchor on the PROJECTION anchor (last
        # successful match), not on show_started_at + show_start_seg=0.
        # The original formula `show_start_seg + (now - show_started_at) * pace`
        # multiplied pace by the FULL elapsed-since-show-start (~20 min), so
        # any pace-estimate error got a huge lever arm. On 2026-05-07 the
        # show jumped seg 248 → 475 because pace=0.4 segs/s × 1225s = +485,
        # despite the actor having been confirmed at seg 247 just 28s prior.
        # By anchoring on the latest match, the lever arm collapses to "time
        # since last match" — typically a few seconds, max EMERGENCY_THRESHOLD
        # × chunk_dur worth of cascade. The broadcast helper
        # (_compute_expected_for_broadcast) and overlay helper
        # (compute_search_overlay) already use this anchor; rescue was the
        # one place still using the broken formula.
        has_proj_anchor = (
            getattr(state_obj, "_projection_anchor_at", None) is not None
            and getattr(state_obj, "_projection_anchor_seg", None) is not None
        )
        if has_proj_anchor:
            elapsed = now - state_obj._projection_anchor_at
            expected_seg_raw = state_obj._projection_anchor_seg + elapsed * pace
        else:
            # Pre-first-match fallback (no projection anchor yet) — use
            # show start origin. Lever arm is small here too because we
            # haven't been running long.
            elapsed = now - state_obj.show_started_at
            expected_seg_raw = state_obj.show_start_seg + elapsed * pace
        # Silence-freeze defense (2026-05-10): same clamp as broadcast
        # helper. If the actor isn't speaking (music interlude, pause,
        # scene transition), the rescue's expected_seg is frozen at the
        # last match anchor — the rescue scan looks where the actor
        # actually is, not where wall-clock pace would put them.
        expected_seg_raw = _clamp_during_silence(state_obj, now, expected_seg_raw)
        confidence = live_conf
        pace_source = "live"
    else:
        # Fall back to empirical pace_table if loaded — uses the
        # match-anchor when available so the projection follows reality
        # after each forward leap.
        expected_seg = _empirical_expected_with_anchor(state_obj, now)
        if expected_seg is not None:
            # Silence-freeze (2026-05-10): same clamp as the live branch.
            # Empirical without this clamp would still drift the rescue
            # scan target forward through music/pauses (the pace_table
            # encodes seg-per-second timing regardless of speech).
            expected_seg_raw = _clamp_during_silence(
                state_obj, now, float(expected_seg)
            )
            confidence = EMERGENCY_EMPIRICAL_CONF
            pace_source = "empirical"
        if pace_source is None:
            return None  # neither live nor empirical available
    # Gate 5: Tier 2 module loaded
    if not (HAS_TIER2 and emb_tier2 is not None):
        return None
    if emb_tier2._session is None:
        return None

    # Compute expected segment (clamp to bounds)
    n_segs = len(state_obj.segments)
    if n_segs == 0:
        return None
    expected_seg = int(round(expected_seg_raw))
    expected_seg = max(0, min(n_segs - 1, expected_seg))

    # Defense-in-depth cap (2026-05-08, Joris): even after the projection-
    # anchor fix, hard-cap how far ahead expected_seg can sit relative to
    # the last known position. The last known position is the higher of
    # current_pos (where the matcher ACTUALLY is) and _projection_anchor_seg
    # (where the latest match landed). If pace × Δt produces a projection
    # beyond [last_known + MAX_RESCUE_FORWARD_JUMP], we clamp.
    # Why both anchors: current_pos can lag (matcher stuck), and
    # _projection_anchor_seg is set on every match including manual GOTO.
    # Using max(current_pos, projection_anchor_seg) covers both cases.
    last_known = int(state_obj.current_pos)
    proj_seg = getattr(state_obj, "_projection_anchor_seg", None)
    if proj_seg is not None:
        last_known = max(last_known, int(proj_seg))
    cap = last_known + MAX_RESCUE_FORWARD_JUMP
    if expected_seg > cap:
        log.info(
            f"RESCUE_CAP: expected_seg={expected_seg} clamped to {cap} "
            f"(last_known={last_known}, max_jump={MAX_RESCUE_FORWARD_JUMP}, "
            f"source={pace_source}). The pace projection wanted to leap further "
            f"but the safety cap prevents runaway."
        )
        expected_seg = cap
    # Don't clamp below — backward search is already constrained by
    # dynamic_tier3_bounds (25% of width is backward), and expected_seg
    # being slightly behind last_known is benign (the scan window covers
    # forward anyway).

    # Scan range — clamp to segments bounds
    # Dynamic asymmetric bounds (2026-05-05 evening): grows segment-by-
    # segment as the cascade deepens past EMERGENCY_THRESHOLD. Biased
    # forward (75% of range ahead of expected_seg, 25% behind) since
    # the actor only advances through the script. Matches the cockpit
    # overlay's visual asymmetry. Pass `now` so the pace-proportional
    # halfwidth (Change B, 2026-05-08) sees this rescue's wallclock.
    backward, forward = dynamic_tier3_bounds(state_obj, now)
    start_idx = max(0, expected_seg - backward)
    end_idx = min(n_segs, expected_seg + forward + 1)

    already_spoken = {i for i, s in enumerate(state_obj.segments) if s.spoken}

    # Change C (2026-05-08): pass T3_BASE as the scan floor so we admit
    # the widest set of candidates; the per-candidate distance ramp
    # (`adaptive_tier_threshold`) is applied below to the returned best
    # match. This way far-jump candidates need higher confidence, while
    # near-anchor candidates are accepted at the (unchanged) base.
    #
    # Cascade decay (2026-05-11): mirror T1's anti_skip_floor on the T3
    # scan floor AND on the per-candidate ramp base. Rationale: T3 fires
    # only at cascade>=EMERGENCY_THRESHOLD (25), already well past
    # decay_full=20 — so the floor will typically have saturated at
    # soft_floor=0.50. This widens the candidate pool when the matcher
    # has been deeply stuck, in line with the temporal-decay principle.
    # Gated by tier_threshold_decay_enabled — no-op when False.
    _t3_decayed_base = temporal_decay_floor(T3_BASE, state_obj.no_match_count)
    result = emb_tier2.tier2_match_in_range(
        transcription,
        start_idx=start_idx,
        end_idx=end_idx,
        threshold=_t3_decayed_base,
        already_spoken=already_spoken,
    )

    # Apply the Change C distance ramp to the best candidate. `far` is
    # the maximum distance from expected_seg the scan window covers
    # (max of backward / forward halfwidths).
    if result is not None:
        cand_idx, cand_sim = result
        cand_distance = abs(cand_idx - expected_seg)
        ramp_far = max(int(backward), int(forward))
        # The ramp's `base` uses the SAME cascade-decayed value so a near-
        # anchor candidate at deep cascade is accepted at the soft floor;
        # far_cap remains the strict ceiling for far candidates.
        per_distance_threshold = adaptive_tier_threshold(
            base=_t3_decayed_base,
            far_cap=T3_FAR_CAP,
            distance=cand_distance,
            inside=T3_INSIDE_DISTANCE,
            far=ramp_far,
        )
        if cand_sim < per_distance_threshold:
            log.info(
                f"RESCUE_RAMP_REJECT: cand_seg={cand_idx} "
                f"sim={cand_sim:.2f} < ramp_thr={per_distance_threshold:.2f} "
                f"(distance={cand_distance}, far={ramp_far})"
            )
            result = None

    if result is None:
        log.info(
            f"RESCUE_FAILED: cascade={state_obj.no_match_count} "
            f"expected_seg={expected_seg} range=[{start_idx},{end_idx}) "
            f"source={pace_source} conf={confidence:.2f}"
        )
        # T2 (2026-05-05): cockpit telemetry — record the failed attempt
        # so the cockpit can show "we tried but missed" markers on the
        # cascade row.
        record_rescue_event(state_obj, ts=now, fired=False,
                             cascade=state_obj.no_match_count,
                             from_pos=state_obj.current_pos, to_pos=None,
                             expected_seg=expected_seg, similarity=None,
                             pace_source=pace_source, pace_conf=confidence)
        return None

    # Hit — bookkeeping mutations only; caller handles state advance.
    idx, sim = result
    state_obj._emergency_rescue_count += 1
    state_obj._last_emergency_rescue_at = now
    # T2 (2026-05-05): cockpit telemetry
    record_rescue_event(state_obj, ts=now, fired=True,
                         cascade=state_obj.no_match_count,
                         from_pos=state_obj.current_pos, to_pos=idx,
                         expected_seg=expected_seg, similarity=sim,
                         pace_source=pace_source, pace_conf=confidence)
    log.info(
        f"RESCUE_FIRED: cascade={state_obj.no_match_count} "
        f"jumped current_pos={state_obj.current_pos} → {idx} "
        f"sim={sim:.2f} expected_seg={expected_seg} source={pace_source} "
        f"conf={confidence:.2f} count={state_obj._emergency_rescue_count}"
    )
    return (idx, sim)


# ── Audio recording (R1, 2026-05-05) ─────────────────────────────
# Continuous audio recording for post-show diagnostic analysis. Each
# show's raw audio is written to a lossless WAV file (16-bit PCM mono,
# 16kHz — matcher's native sample rate) using Python's stdlib `wave`
# module. No external dependencies (ffmpeg not required).
#
# Why WAV via stdlib (not FLAC via ffmpeg subprocess):
#   - The target machine may lack ffmpeg. WAV via stdlib works on every
#     Python install.
#   - Lossless = zero codec ambiguity for ASR debugging.
#   - Bit-exact representation of what Parakeet sees (16-bit s16le PCM).
#   - Trade-off: 144 MB/show vs 85 MB FLAC. 14 days × 6 shows ≈ 870 MB.
#     Acceptable; per Joris this is a temporary measure for the
#     diagnostic phase.
#
# Files are named with ISO timestamp + session UUID so multiple server
# restarts within a day produce distinct files.
#
# Failure mode: if disk is full or write fails, the recorder
# self-disables silently and the audio pipeline keeps running. The show
# is NOT load-bearing on recording.
#
# Lifecycle:
#   - .start()  opens .wav.partial via wave.open(), writes header
#   - .feed(samples)  converts float32 → int16 and writes frames
#   - .stop()  closes the wave file, renames .wav.partial → .wav
#   - .stop() is idempotent and safe to call multiple times


class AudioRecorder:
    """Records the show's audio to a lossless WAV file using Python's
    stdlib `wave` module. Designed to be called from the same
    audio_callback that feeds the matcher pipeline — feed() must be
    cheap and never raise.

    No external subprocess; uses only stdlib + numpy (already imported).
    """

    EXTENSION = ".wav"

    def __init__(
        self,
        output_dir,
        sample_rate: int = 16000,
        bitrate_kbps: int = 0,  # ignored for WAV (lossless); kept for API compat
        enabled: bool = True,
    ):
        self.output_dir = Path(output_dir)
        self.sample_rate = int(sample_rate)
        self.bitrate_kbps = int(bitrate_kbps)  # cosmetic for WAV
        self.enabled = bool(enabled)
        self._wav: Optional[wave.Wave_write] = None
        self._stopped = False
        self._lock = threading.Lock()
        self.partial_path: Optional[Path] = None
        self.final_path: Optional[Path] = None

    @property
    def is_active(self) -> bool:
        """True iff the wave file is open and accepting writes."""
        return (
            self.enabled
            and self._wav is not None
            and not self._stopped
        )

    def start(self) -> None:
        """Open the WAV file. No-op if disabled or already running.
        Safe to call multiple times — second call is a no-op if already
        open."""
        if not self.enabled:
            return
        if self._wav is not None:
            return  # already started

        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            log.warning(f"AudioRecorder: cannot create output dir: {e}")
            self.enabled = False
            return

        # Filename: 2026-05-07_19-00-00_<8-char-id>.wav.partial
        ts = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        sid = uuid.uuid4().hex[:8]
        self.partial_path = self.output_dir / f"{ts}_{sid}{self.EXTENSION}.partial"
        self.final_path = self.output_dir / f"{ts}_{sid}{self.EXTENSION}"

        try:
            wf = wave.open(str(self.partial_path), "wb")
            wf.setnchannels(1)             # mono
            wf.setsampwidth(2)             # 16-bit
            wf.setframerate(self.sample_rate)
            self._wav = wf
            log.info(
                f"AudioRecorder: recording to {self.partial_path.name} "
                f"({self.sample_rate}Hz mono 16-bit WAV, lossless)"
            )
        except (OSError, wave.Error) as e:
            log.warning(f"AudioRecorder: WAV open failed: {e}")
            self.enabled = False
            self._wav = None

    def feed(self, samples) -> None:
        """Write float32 mono samples (in [-1.0, 1.0]) to the WAV file.
        Converted to int16 PCM. Never raises. On error, self-disables to
        avoid repeated crashes flooding the log.
        """
        if not self.is_active:
            return
        try:
            arr = np.asarray(samples, dtype=np.float32)
            if arr.ndim > 1:
                arr = arr[:, 0] if arr.shape[1] >= 1 else arr.flatten()
            # float32 in [-1, 1] → int16 in [-32768, 32767]
            # Clip first to handle any out-of-range samples without overflow.
            np.clip(arr, -1.0, 1.0, out=arr)
            int16 = (arr * 32767.0).astype(np.int16)
            self._wav.writeframes(int16.tobytes())
        except (OSError, ValueError, wave.Error) as e:
            log.warning(f"AudioRecorder: feed error, self-disabling: {e}")
            self._stopped = True
            try:
                self._wav.close()
            except Exception:
                pass

    def stop(self) -> None:
        """Close the WAV file and rename .wav.partial → .wav.
        Idempotent."""
        with self._lock:
            if self._stopped or self._wav is None:
                self._stopped = True
                # Still try the rename in case of crash-stop where the
                # wave file got opened then never written; or where stop
                # is called after a feed-error self-disable.
                if (self.partial_path and self.partial_path.exists()
                        and self.final_path
                        and not self.final_path.exists()):
                    try:
                        self.partial_path.rename(self.final_path)
                    except OSError:
                        pass
                return
            self._stopped = True

        # Close the wave file (writes the final RIFF header chunk size)
        try:
            self._wav.close()
        except Exception:
            pass

        # Rename partial → final
        try:
            if (self.partial_path and self.partial_path.exists()
                    and self.final_path):
                self.partial_path.rename(self.final_path)
                log.info(f"AudioRecorder: saved {self.final_path.name}")
        except OSError as e:
            log.warning(f"AudioRecorder: rename failed: {e}")


def gc_old_recordings(directory, retention_days: int = 14) -> list:
    """Delete recording files older than retention_days. Returns list of
    deleted paths. Silent on missing dir or empty dir.

    Only touches recording artifacts (*.wav, *.wav.partial — plus the
    legacy *.flac / *.opus and their partials in case any are present
    from earlier format experiments). Leaves other files (READMEs,
    configs, etc.) untouched.
    """
    d = Path(directory)
    if not d.exists() or not d.is_dir():
        return []
    cutoff = time.time() - retention_days * 86400
    deleted = []
    patterns = (
        "*.wav", "*.wav.partial",
        "*.flac", "*.flac.partial",  # legacy; harmless if absent
        "*.opus", "*.opus.partial",  # legacy; harmless if absent
    )
    for pattern in patterns:
        for f in d.glob(pattern):
            try:
                if f.stat().st_mtime < cutoff:
                    f.unlink()
                    deleted.append(f)
            except OSError:
                continue
    if deleted:
        log.info(
            f"AudioRecorder GC: deleted {len(deleted)} recordings older than "
            f"{retention_days} days"
        )
    return deleted


# ── Cockpit telemetry producers (T1, 2026-05-05) ─────────────────
# These helpers append events to state._telemetry buffers. They are
# called from the matching pipeline (Tier 1/2/3 success paths, NO_MATCH
# path, periodic main-loop tick, settings-change handler). All helpers
# are pure-state — they only mutate state._telemetry, never the matcher
# state itself. Persistence + REST/WS exposure are layered on top in
# later T-steps.


def _broadcast_telem_event(category: str, event: dict) -> None:
    """T5 helper: schedule a WS broadcast of a single telemetry event.
    Threadsafe — most producers run on the matcher worker thread, not
    the asyncio loop. Silently swallows errors to keep producers cheap.
    """
    loop = getattr(state, "_loop", None)
    if loop is None or not loop.is_running():
        return
    payload = {"type": "telemetry_event", "category": category, "event": event}
    try:
        asyncio.run_coroutine_threadsafe(broadcast(payload), loop)
    except Exception:
        pass


def record_match_event(state_obj, ts: float, mode: str, seg_idx: int,
                        confidence: float, skip_count: int,
                        transcribe_time_ms: int, fr_text: str) -> None:
    """Append a successful Tier 1/2/3 match to telemetry. mode is one of
    'B' (Tier 1 string), 'B2' (Tier 2 semantic), 'B3' (Tier 3 rescue)."""
    ev = {
        "ts": float(ts),
        "mode": str(mode),
        "seg_idx": int(seg_idx),
        "conf": float(confidence),
        "skip": int(skip_count),
        "lat_ms": int(transcribe_time_ms),
        "fr": (fr_text or "")[:120],  # cap for memory
    }
    state_obj._telemetry["match_events"].append(ev)
    _broadcast_telem_event("match_events", ev)


def record_no_match_event(state_obj, ts: float, streak: int,
                           fr_text: str, transcribe_time_ms: int) -> None:
    """Append a NO_MATCH event to telemetry."""
    ev = {
        "ts": float(ts),
        "streak": int(streak),
        "fr": (fr_text or "")[:120],
        "lat_ms": int(transcribe_time_ms),
    }
    state_obj._telemetry["no_match_events"].append(ev)
    _broadcast_telem_event("no_match_events", ev)


def record_rescue_event(state_obj, ts: float, fired: bool, cascade: int,
                         from_pos: int, to_pos: Optional[int],
                         expected_seg: Optional[int],
                         similarity: Optional[float],
                         pace_source: Optional[str],
                         pace_conf: float) -> None:
    """Append a Tier 3 rescue event (success OR failure) to telemetry."""
    ev = {
        "ts": float(ts),
        "fired": bool(fired),
        "cascade": int(cascade),
        "from_pos": int(from_pos),
        "to_pos": int(to_pos) if to_pos is not None else None,
        "expected_seg": int(expected_seg) if expected_seg is not None else None,
        "sim": float(similarity) if similarity is not None else None,
        "pace_source": pace_source,
        "pace_conf": float(pace_conf),
    }
    state_obj._telemetry["rescue_events"].append(ev)
    _broadcast_telem_event("rescue_events", ev)


def record_settings_change(state_obj, ts: float, key: str, old, new) -> None:
    """Append a settings change to telemetry. No-op if old == new
    (operator wiggled the slider without committing)."""
    if old == new:
        return
    ev = {
        "ts": float(ts),
        "key": str(key),
        "old": old,
        "new": new,
    }
    state_obj._telemetry["settings_changes"].append(ev)
    _broadcast_telem_event("settings_changes", ev)


def record_mark(state_obj, ts: float, label: str) -> None:
    """Append an operator-dropped mark (Mark Moment button) to the
    cockpit's marks buffer + broadcast for live cross-row vertical line."""
    ev = {
        "ts": float(ts),
        "label": (label or "")[:100],
    }
    state_obj._telemetry["marks"].append(ev)
    _broadcast_telem_event("marks", ev)


def record_periodic_sample(state_obj, ts: float,
                            expected_seg: Optional[int],
                            expected_source: Optional[str],
                            expected_conf: float) -> None:
    """1Hz tick from the main loop — sample cascade depth + position
    + expected position + audio energy + search-window overlay."""
    cascade_ev = {
        "ts": float(ts),
        "streak": int(state_obj.no_match_count),
    }
    position_ev = {
        "ts": float(ts),
        "pos": int(state_obj.current_pos),
        "expected": int(expected_seg) if expected_seg is not None else None,
        "source": expected_source,
        "conf": float(expected_conf),
    }
    audio_ev = {
        "ts": float(ts),
        "energy": float(getattr(state_obj, "_last_audio_energy", 0.0)),
    }
    # Dynamic search overlay (2026-05-05 evening). Computed at periodic-
    # sample time so the cockpit can render the translucent rectangle.
    overlay = compute_search_overlay(state_obj, now=ts)
    overlay_ev = None
    if overlay is not None:
        overlay_ev = {"ts": float(ts), **overlay}
    state_obj._telemetry["cascade_series"].append(cascade_ev)
    state_obj._telemetry["position_series"].append(position_ev)
    state_obj._telemetry["audio_series"].append(audio_ev)
    # T5: bundle the periodic sample into ONE WS message so the cockpit
    # gets cascade + position + audio + overlay simultaneously (lockstep).
    # Also include show_started_at so the cockpit can render the show
    # clock as "elapsed since show start" (zero before SHOW_STARTED fires).
    loop = getattr(state_obj, "_loop", None)
    if loop is not None and loop.is_running():
        payload = {
            "type": "telemetry_periodic",
            "cascade": cascade_ev,
            "position": position_ev,
            "audio": audio_ev,
            "overlay": overlay_ev,
            "show_started_at": state_obj.show_started_at,  # None before show start
            "show_start_seg": state_obj.show_start_seg,
        }
        try:
            asyncio.run_coroutine_threadsafe(broadcast(payload), loop)
        except Exception:
            pass


# ── Cockpit session persistence (T4, 2026-05-05) ─────────────────
# Per-session JSON dumps to disk. Each server boot allocates a session_id
# = "YYYY-MM-DD_HH-MM-SS_<8hex>". Periodic snapshots + final shutdown
# dump write the entire telemetry buffer + config + metadata to
# {BASE_DIR}/sessions/{session_id}.json.
#
# Atomic write: dump to .tmp, fsync, rename — the rename is atomic on
# POSIX/NTFS so loaders never see partial files.


def generate_session_id() -> str:
    """Return a fresh session ID: 'YYYY-MM-DD_HH-MM-SS_<8hex>'."""
    ts = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    suffix = uuid.uuid4().hex[:8]
    return f"{ts}_{suffix}"


def serialize_session(state_obj, session_id: str, started_at_iso: str,
                       version: str, config: dict) -> dict:
    """Build the JSON-ready dict for a session snapshot.

    Converts the deque-based telemetry buffers to lists. Caps each event
    at the buffer's current contents (no truncation here — the bounded
    deques already cap memory).
    """
    telem_lists = {}
    for key, buf in state_obj._telemetry.items():
        telem_lists[key] = list(buf)
    return {
        "schema_version": 1,
        "session_id": session_id,
        "started_at": started_at_iso,
        "version": version,
        "config": dict(config) if config else {},
        "telemetry": telem_lists,
    }


def write_session_snapshot(state_obj, path, session_id: str,
                             started_at_iso: str, version: str,
                             config: dict) -> bool:
    """Write a session snapshot to disk atomically. Returns True on
    success, False on error (logged and swallowed — never raises)."""
    p = Path(path)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        log.warning(f"write_session_snapshot: cannot create parent dir: {e}")
        return False

    payload = serialize_session(state_obj, session_id, started_at_iso,
                                 version, config)
    tmp = p.with_suffix(p.suffix + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        # Atomic rename — never see a partial file
        tmp.replace(p)
        return True
    except (OSError, TypeError, ValueError) as e:
        log.warning(f"write_session_snapshot failed for {p}: {e}")
        # Clean up temp file if it exists
        try:
            tmp.unlink()
        except OSError:
            pass
        return False


def load_session(path) -> Optional[dict]:
    """Load a session snapshot from disk. Returns None for missing or
    malformed files."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError, ValueError):
        return None


def list_session_files(directory) -> list:
    """List session IDs in the given directory (newest first by ID,
    which is also chronological since IDs start with ISO timestamps)."""
    d = Path(directory)
    if not d.exists() or not d.is_dir():
        return []
    ids = []
    for f in d.glob("*.json"):
        # Skip .tmp leftovers and non-session files (must match the ID pattern)
        name = f.stem
        # Pattern: YYYY-MM-DD_HH-MM-SS_<8hex>
        if (len(name) == 28 and name[4] == "-" and name[7] == "-"
                and name[10] == "_" and name[13] == "-" and name[16] == "-"
                and name[19] == "_"):
            ids.append(name)
    ids.sort(reverse=True)
    return ids


# ── Whisper processing ───────────────────────────────────────────
# MLX model name mapping
MLX_MODELS = {
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
    "large-v3": "mlx-community/whisper-large-v3-mlx",
    "tiny": "mlx-community/whisper-tiny",
}

class WhisperProcessor:
    def __init__(self, model_size: str = None, device: str = None, compute_type: str = None):
        self.model_size = model_size or CFG.get("model_size", "small")
        self.device = device or CFG.get("device", "cpu")
        self.compute_type = compute_type or CFG.get("compute_type", "int8")
        self.model = None
        self._lock = threading.Lock()
        self.use_parakeet = HAS_PARAKEET
        self.use_mlx = HAS_MLX and not HAS_PARAKEET
        self.mlx_repo = None
        self.parakeet_model = None

    def load(self):
        if self.use_parakeet:
            log.info(f"Backend: Parakeet TDT v3 (ONNX)")
            log.info("Loading Parakeet model...")
            try:
                t = time.time()
                self.parakeet_model = onnx_asr.load_model('nemo-parakeet-tdt-0.6b-v3', quantization='int8')
                log.info(f"Parakeet loaded in {time.time()-t:.1f}s")
                log.info("Warming up...")
                silence = np.zeros(16000, dtype=np.float32)
                with self._lock:
                    self.parakeet_model.recognize(silence, sample_rate=16000)
                log.info("Model warm")
            except Exception as e:
                log.warning(f"Parakeet failed to load: {e}")
                log.warning("Falling back to faster-whisper...")
                self.use_parakeet = False
                self.use_mlx = False
                # Fall through to faster-whisper below
        if self.use_parakeet and self.parakeet_model is not None:
            return  # Parakeet loaded successfully, done

        if not self.use_parakeet and not self.use_mlx:
            # Parakeet failed or unavailable, load faster-whisper as fallback
            try:
                from faster_whisper import WhisperModel as FW
                log.info(f"Backend: faster-whisper (CPU fallback)")
                log.info(f"Loading model: {self.model_size}")
                t = time.time()
                self.model = FW(self.model_size, device=self.device, compute_type=self.compute_type)
                log.info(f"Model loaded in {time.time()-t:.1f}s")
                log.info("Warming up...")
                silence = np.zeros(16000, dtype=np.float32)
                with self._lock:
                    list(self.model.transcribe(silence, language="fr", task="transcribe")[0])
                log.info("Model warm")
            except Exception as e:
                log.error(f"faster-whisper also failed: {e}")
            return

        if not self.use_parakeet and self.use_mlx:
            self.mlx_repo = MLX_MODELS.get(self.model_size, f"mlx-community/whisper-{self.model_size}")
            log.info(f"Backend: MLX (Apple Silicon Metal GPU)")
            log.info(f"Loading MLX model: {self.mlx_repo}")
            t = time.time()
            silence = np.zeros(16000, dtype=np.float32)
            mlx_whisper.transcribe(silence, path_or_hf_repo=self.mlx_repo, language="fr", task="transcribe")
            log.info(f"MLX model loaded + warm in {time.time()-t:.1f}s")

    def transcribe_french(self, audio: np.ndarray, initial_prompt: str = "") -> str:
        with self._lock:
            if self.use_parakeet:
                result = self.parakeet_model.recognize(audio, sample_rate=16000)
                return result.strip() if isinstance(result, str) else str(result).strip()
            elif self.use_mlx:
                result = mlx_whisper.transcribe(
                    audio, path_or_hf_repo=self.mlx_repo,
                    language="fr", task="transcribe",
                    initial_prompt=initial_prompt or None,
                )
                return result.get("text", "").strip()
            else:
                if self.model is None:
                    return ""
                segments, _ = self.model.transcribe(
                    audio, language="fr", task="transcribe",
                    initial_prompt=initial_prompt or None,
                    vad_filter=False, beam_size=5,
                )
                return " ".join(s.text.strip() for s in segments).strip()

    def translate_to_english(self, audio: np.ndarray) -> str:
        # Parakeet doesn't support translation — return empty
        # (Option A is disabled anyway)
        if self.use_parakeet:
            return ""
        with self._lock:
            if self.use_mlx:
                result = mlx_whisper.transcribe(
                    audio, path_or_hf_repo=self.mlx_repo,
                    language="fr", task="translate",
                )
                return result.get("text", "").strip()
            else:
                if self.model is None:
                    return ""
                segments, _ = self.model.transcribe(
                    audio, language="fr", task="translate",
                    initial_prompt=None,
                    vad_filter=False, beam_size=5,
                )
                return " ".join(s.text.strip() for s in segments).strip()

# ── VAD (Voice Activity Detection) ───────────────────────────────
class VADProcessor:
    def __init__(self):
        self.sample_rate = CFG.get("sample_rate", 16000)
        self.use_silero = False

        # Silero VAD requires torch. Without torch, fall back to energy-based VAD
        # (which is what the live streaming pipeline uses anyway).
        if not HAS_TORCH:
            log.info("torch not installed — using energy-based VAD.")
        else:
            # Try Silero VAD (best quality) — may fail on some Windows setups
            try:
                from silero_vad import load_silero_vad, get_speech_timestamps, collect_chunks
                self.model = load_silero_vad()
                self._get_ts = get_speech_timestamps
                self._collect = collect_chunks
                self.use_silero = True
                log.info("Silero VAD loaded (pip)")
            except Exception:
                try:
                    torch.hub._validate_not_a_forked_repo = lambda *args, **kwargs: True
                    self.model, utils = torch.hub.load(
                        repo_or_dir='snakers4/silero-vad', model='silero_vad', trust_repo=True)
                    self._get_ts = utils[0]
                    self._collect = utils[4]
                    self.use_silero = True
                    log.info("Silero VAD loaded (torch.hub)")
                except Exception as e:
                    log.warning(f"Silero VAD unavailable ({e}). Using energy-based VAD.")
                    log.warning("This works fine for clear speech (lapel mic). Less accurate with background noise.")

    def extract_speech(self, audio: np.ndarray) -> Optional[np.ndarray]:
        if self.use_silero:
            return self._extract_silero(audio)
        return self._extract_energy(audio)

    def _extract_silero(self, audio: np.ndarray) -> Optional[np.ndarray]:
        audio_tensor = torch.FloatTensor(audio)
        timestamps = self._get_ts(
            audio_tensor, self.model,
            sampling_rate=self.sample_rate,
            threshold=CFG.get("vad_threshold", 0.5),
            min_speech_duration_ms=CFG.get("min_speech_duration_ms", 500),
            max_speech_duration_s=CFG.get("max_speech_duration_ms", 15000) / 1000,
            speech_pad_ms=CFG.get("speech_pad_ms", 300),
        )
        if not timestamps:
            return None
        speech = self._collect(timestamps, audio_tensor)
        return speech.numpy()

    def _extract_energy(self, audio: np.ndarray) -> Optional[np.ndarray]:
        """Simple energy-based VAD. Works well for clear single-speaker audio.

        The threshold reads from CFG["energy_threshold"] so the operator's
        "Sensibilité micro" slider controls BOTH the local-mic path
        (StreamingAudioProcessor) and the remote-mic path (this VAD).
        Browser audio with autoGainControl can sit well below 0.015 — the
        slider lets the operator adapt without code changes.
        """
        frame_len = int(self.sample_rate * 0.03)  # 30ms frames
        energy_threshold = CFG.get("energy_threshold", 0.002)  # RMS threshold for speech (slider-controlled)
        min_speech_frames = int(0.5 / 0.03)  # 500ms minimum

        # Compute per-frame energy
        n_frames = len(audio) // frame_len
        if n_frames == 0:
            return None
        frames = audio[:n_frames * frame_len].reshape(n_frames, frame_len)
        energies = np.sqrt(np.mean(frames ** 2, axis=1))

        # Find speech regions
        is_speech = energies > energy_threshold
        if not np.any(is_speech):
            return None

        # Find first and last speech frame, with padding
        speech_indices = np.where(is_speech)[0]
        if len(speech_indices) < min_speech_frames:
            return None

        pad_frames = int(0.3 / 0.03)  # 300ms padding
        start = max(0, speech_indices[0] - pad_frames) * frame_len
        end = min(len(audio), (speech_indices[-1] + pad_frames + 1) * frame_len)

        return audio[start:end]

# ── Streaming Audio Pipeline (Optimization #1) ───────────────────
# Instead of fixed chunks, detect speech boundaries with rolling buffer
class StreamingAudioPipeline:
    """
    Rolling buffer audio pipeline that triggers on speech pauses.
    Sends audio to Whisper when VAD detects end-of-utterance, not on fixed timer.
    Falls back to max duration to prevent infinite buffering.
    """
    def __init__(self, process_fn, vad: VADProcessor, sample_rate: int = 16000):
        self.process_fn = process_fn
        self.vad = vad
        self.sample_rate = sample_rate

        self.buffer = []
        self.silence_counter = 0
        self.speech_detected = False
        self.lock = threading.Lock()

        # Timing params
        self.min_speech_s = CFG.get("min_speech_s", 0.5)  # Minimum speech before processing
        self.silence_trigger_s = 0.8  # Wait for natural pauses
        self.max_buffer_s = CFG.get("chunk_duration_s", 4)  # Max buffer before forced send
        self.block_duration_s = 0.1  # Audio block size (100ms)

        self.min_speech_samples = int(self.min_speech_s * sample_rate)
        self.silence_trigger_samples = int(self.silence_trigger_s * sample_rate)
        self.max_buffer_samples = int(self.max_buffer_s * sample_rate)

        # Simple energy-based speech detection for fast per-block checks
        self.energy_threshold = CFG.get("energy_threshold", 0.003)  # Low threshold for max sensitivity

        # ── Sliding-window ASR mode (opt-in) ──
        # When enabled: emit a chunk every `sliding_hop_s` seconds containing the
        # most recent `sliding_window_s` seconds of audio. Trade-off: lower latency
        # on continuous monologue (no waiting for silence), but higher CPU load
        # because the ASR worker re-transcribes overlapping audio. The existing
        # find_match anti-skip + skip-decay logic deduplicates: if a sliding chunk
        # matches a segment already spoken, seg.spoken=True turns the second hit
        # into a no-op. When disabled (default), behavior is unchanged.
        self.sliding_window_enabled = bool(CFG.get("sliding_window_enabled", False))
        self.sliding_window_s = float(CFG.get("sliding_window_s", 1.5))
        self.sliding_hop_s = float(CFG.get("sliding_hop_s", 0.5))  # user-configured baseline
        self._last_hop_ts = 0.0  # monotonic timestamp of last sliding-window emit

        # ── Adaptive hop ──
        # When Parakeet inference consistently takes longer than the configured hop,
        # the processing queue saturates and stale-drops fire. We track a rolling
        # median of recent transcription latencies; the EFFECTIVE hop used for the
        # sliding-window trigger is max(user_hop, median_latency * margin).
        # This means: if Parakeet slows down (load, hard passage), we automatically
        # space out chunks so the worker can keep up. When it speeds up again, the
        # median decays and the effective hop returns to the user baseline.
        self.adaptive_hop_enabled = bool(CFG.get("adaptive_hop_enabled", True))
        self.adaptive_hop_margin = float(CFG.get("adaptive_hop_margin", 1.15))
        self.adaptive_hop_cap_s = float(CFG.get("adaptive_hop_cap_s", 1.5))  # never exceed this
        self._latency_samples: list[float] = []  # last N transcribe_time values (seconds)
        self._latency_window = 8  # rolling window size
        self._effective_hop_s = self.sliding_hop_s  # what we actually use, updated on each transcription

    def record_latency(self, transcribe_time: float):
        """Called by the processing thread after each Parakeet call. Updates
        the rolling median and recomputes the effective hop."""
        if not self.adaptive_hop_enabled:
            return
        self._latency_samples.append(float(transcribe_time))
        if len(self._latency_samples) > self._latency_window:
            self._latency_samples.pop(0)
        if len(self._latency_samples) >= 3:
            # Median of last N
            sorted_s = sorted(self._latency_samples)
            median = sorted_s[len(sorted_s) // 2]
            target = max(self.sliding_hop_s, median * self.adaptive_hop_margin)
            target = min(target, self.adaptive_hop_cap_s)
            # Only log on meaningful change (>0.05s)
            if abs(target - self._effective_hop_s) >= 0.05:
                log.info(f"Adaptive hop: {self._effective_hop_s:.2f}s → {target:.2f}s (median Parakeet latency = {median:.2f}s)")
            self._effective_hop_s = target

    def feed(self, audio_block: np.ndarray):
        """Feed a small audio block (100ms) into the pipeline."""
        if state.paused:
            return

        with self.lock:
            self.buffer.extend(audio_block.tolist())

            # Quick energy check on this block
            energy = np.sqrt(np.mean(audio_block ** 2))
            is_speech = energy > self.energy_threshold

            # T2 (cockpit): stash the latest energy for the 1Hz sampler
            # to read into audio_series telemetry. Plain assignment on a
            # float is atomic in CPython; no lock needed.
            try:
                state._last_audio_energy = float(energy)
            except Exception:
                pass

            # Broadcast audio level to operator panel
            try:
                loop = getattr(state, '_loop', None)
                if loop and loop.is_running():
                    asyncio.run_coroutine_threadsafe(
                        broadcast({"type": "audio_level", "level": float(energy)}), loop)
            except:
                pass

            if is_speech:
                self.speech_detected = True
                self.silence_counter = 0
                # 2026-05-10 (Joris): expose "last time speech was heard"
                # to AppState so projection helpers can freeze the
                # expected_seg cursor during silence (music interludes,
                # scene transitions). Plain monotonic-clock assignment
                # on a float is atomic; no lock needed.
                try:
                    state._last_speech_ts = float(time.monotonic())
                except Exception:
                    pass
            else:
                self.silence_counter += len(audio_block)

            buffer_len = len(self.buffer)

            # Trigger conditions:
            should_process = False
            chunk_to_send = None  # when set, this is the audio array to hand off
            clear_buffer_after_send = True  # sliding-window mode keeps the tail

            sliding_on = self.sliding_window_enabled

            # 1. Silence-pause trigger (natural sentence break).
            #    Disabled in sliding-window mode — otherwise we'd emit twice for
            #    the same utterance (once on hop, once on silence). The sliding
            #    hop naturally covers the end-of-sentence moment.
            if (not sliding_on and
                self.speech_detected and
                buffer_len >= self.min_speech_samples and
                self.silence_counter >= self.silence_trigger_samples):
                should_process = True
                log.debug(f"Trigger: silence pause after {buffer_len/self.sample_rate:.1f}s speech")

            # 2. Buffer too long — force process to avoid lag.
            #    Kept active in BOTH modes as a safety net (if the hop loop
            #    stalls or the actor talks for very long without hop firing).
            if buffer_len >= self.max_buffer_samples and self.speech_detected:
                should_process = True
                log.debug(f"Trigger: max buffer {buffer_len/self.sample_rate:.1f}s")

            if should_process:
                chunk_to_send = np.array(self.buffer, dtype=np.float32)
                self.buffer = []
                self.silence_counter = 0
                self.speech_detected = False

            # 3. Sliding-window trigger. Emit a window every `sliding_hop_s`
            #    seconds containing the last `sliding_window_s` seconds of audio.
            #    Overlapping chunks give low-latency partial transcriptions for
            #    continuous monologue. We DO NOT clear the buffer here — only
            #    trim it so memory stays bounded.
            if sliding_on and self.speech_detected and chunk_to_send is None:
                now_mono = time.monotonic()
                # Use effective hop (adaptive) instead of static sliding_hop_s
                effective_hop = self._effective_hop_s if self.adaptive_hop_enabled else self.sliding_hop_s
                if (now_mono - self._last_hop_ts) >= effective_hop:
                    window_samples = int(self.sliding_window_s * self.sample_rate)
                    if buffer_len >= min(window_samples, self.min_speech_samples):
                        tail = self.buffer[-window_samples:] if buffer_len > window_samples else list(self.buffer)
                        chunk_to_send = np.array(tail, dtype=np.float32)
                        clear_buffer_after_send = False
                        self._last_hop_ts = now_mono
                        # Trim buffer to ~window length so we don't grow unbounded.
                        # Keep one extra window of context for the NEXT hop.
                        keep_n = min(buffer_len, window_samples * 2)
                        self.buffer = self.buffer[-keep_n:]
                        log.debug(f"Trigger: sliding-window hop ({self.sliding_window_s:.1f}s window)")

            if chunk_to_send is not None:
                if clear_buffer_after_send:
                    # Silence/max-buffer path already reset self.buffer above.
                    pass
                # Process in background thread
                threading.Thread(target=self.process_fn, args=(chunk_to_send,), daemon=True).start()

            # 4. Buffer has only silence, no speech — discard periodically
            if buffer_len > self.max_buffer_samples * 2 and not self.speech_detected:
                # Keep last 1s for context
                keep = int(self.sample_rate * 1.0)
                self.buffer = self.buffer[-keep:]
                self.silence_counter = 0

# ── Parallel Whisper Pipeline (Optimization #3) ──────────────────
class ParallelPipeline:
    """
    Dual-thread pipeline: while one chunk is being processed,
    the next is already queued. Uses a single Whisper model with a lock,
    but overlaps VAD + pre-processing with inference wait time.
    """
    def __init__(self, whisper: WhisperProcessor, vad: VADProcessor):
        self.whisper = whisper
        self.vad = vad
        # Small buffer for brief Parakeet slowdowns. Adaptive hop handles sustained
        # slowdowns by spacing out chunks at the source; this queue absorbs
        # transient spikes (e.g. first few chunks after a silence, where Parakeet
        # has to rebuild context). Stale-drop policy still applies when saturated.
        self.work_queue = queue.Queue(maxsize=3)
        self.workers = []
        self._start_workers(1)  # Single worker — CPU can't parallelize Whisper

    def _start_workers(self, n: int):
        for i in range(n):
            t = threading.Thread(target=self._worker, name=f"whisper-{i}", daemon=True)
            t.start()
            self.workers.append(t)
        log.info(f"Started {n} Whisper worker threads")

    def _worker(self):
        while state.running:
            try:
                chunk = self.work_queue.get(timeout=1.0)
                if chunk is None:
                    break
                self._process(chunk)
            except queue.Empty:
                continue

    def submit(self, chunk: np.ndarray):
        """Submit audio chunk for processing.

        Stale-drop policy: if the queue is full, the worker is still busy on a
        previous chunk. Rather than dropping the INCOMING (newest) chunk, we
        drop the PENDING (older) chunk and enqueue the new one. This matters
        when a transcribe takes longer than the silence-to-silence interval —
        we always catch up with the most recent audio instead of churning on
        stale audio the actor has already moved past.
        """
        try:
            self.work_queue.put_nowait(chunk)
        except queue.Full:
            # Drop the oldest pending chunk, enqueue the new one.
            try:
                dropped = self.work_queue.get_nowait()
                dropped_sec = len(dropped) / CFG.get("sample_rate", 16000)
                log.warning(f"Queue full — dropping STALE pending chunk ({dropped_sec:.1f}s) in favor of newer audio")
            except queue.Empty:
                pass
            try:
                self.work_queue.put_nowait(chunk)
            except queue.Full:
                # Someone else snuck a chunk in — just drop ours as a last resort
                log.warning("Queue full after stale-drop — dropping incoming chunk")

    def _process(self, chunk: np.ndarray):
        """Full processing pipeline for one audio chunk."""
        # Step 1: VAD
        speech_audio = self.vad.extract_speech(chunk)
        if speech_audio is None or len(speech_audio) < CFG["sample_rate"] * 0.3:
            return

        # Step 2: Speculative prompt (Optimization #2)
        upcoming_prompt = ""
        if state.segments and state.current_pos < len(state.segments):
            upcoming_prompt = get_upcoming_prompt(state.segments, state.current_pos)

        # Step 3: Transcribe French
        t0 = time.time()
        fr_text = self.whisper.transcribe_french(speech_audio, initial_prompt=upcoming_prompt)
        transcribe_time = time.time() - t0

        # Feed latency back to the streaming pipeline for adaptive-hop tuning.
        # Must happen before any early-return so every chunk (including English
        # hallucinations and empties) contributes to the rolling median.
        streaming = getattr(state, '_streaming', None)
        if streaming is not None:
            streaming.record_latency(transcribe_time)

        if not fr_text.strip():
            return

        # English-hallucination filter: Parakeet v3 can't be language-forced and
        # emits English ("Yeah", "Whom the pen", "Mm-hmm") on short/noisy chunks.
        # These never match the French script but still bump no_match_count and
        # last_match_ts, which trips RELAX_SKIP and poisons downstream matches.
        # Skip matching entirely for English-likely transcriptions and do NOT
        # touch any decay state. Log at DEBUG so we don't spam server.log.
        if is_english_transcription(fr_text):
            log.debug(f"Skipping English-likely transcription: {fr_text[:60]}")
            return

        log.info(f"FR [{transcribe_time:.1f}s]: {fr_text[:80]}...")

        # Step 4: Try Option B matching.
        # Anti-skip gating uses anti_skip_floor(skip_count, cascade): a single
        # linear-decay curve that lowers the per-tier confidence floor as the
        # cascade depth grows. Replaces the old NORMAL/RELAX_SKIP/STALE_RELAX
        # split — see Change A in MATCHER_TUNING_V1_SPEC.md and the
        # anti_skip_floor() docstring for the rationale.
        now = time.monotonic()
        time_since_match = now - state.last_match_ts if state.last_match_ts > 0 else 0.0

        # ── Parallel matcher dispatch (2026-05-09, behind feature flag) ──
        # When `parallel_matching_enabled` is True, run the new aggregator
        # (T1 + T2 + T3 in parallel as scoring signals fused via a
        # time-proximity prior) INSTEAD of the existing sequential
        # T1 → T2 → T3 cascade. Default OFF — when OFF, control falls
        # through to the unchanged sequential pipeline below.
        # Spec: PARALLEL_MATCHER_V1_SPEC.md
        if CFG.get("parallel_matching_enabled", False) and state.segments:
            # Lazy import — avoids circulars and skips overhead when flag is OFF.
            from parallel_matcher import parallel_match
            pm_result = parallel_match(state, fr_text, now)
            if pm_result is not None:
                # v1.1 (2026-05-09 02:30): 3-tuple return — `is_strong` gates
                # the re-anchor + pace-feed. Weak matches still ACCEPT (advance
                # current_pos, broadcast subtitle) but do NOT re-anchor pace
                # projection. This breaks the runaway feedback loop seen in
                # the 2026-05-09 01:45 replay where each spurious match
                # re-anchored projection forward and biased the next spurious
                # match. See parallel_matcher._has_strong_evidence for the
                # criteria.
                idx, fused_score, is_strong = pm_result
                segment = state.segments[idx]
                pm_skip = idx - state.current_pos
                # Mark intermediate spoken
                for i in range(state.current_pos, idx + 1):
                    state.segments[i].spoken = True
                state.current_pos = idx + 1
                state.fallback_timer = 0.0
                state.no_match_count = 0
                state.last_match_ts = now
                # Distinguishable mode tag for post-show analysis
                # (B/B2/B3 are sequential tier outputs; "parallel" means
                # the fused aggregator picked this candidate).
                broadcast_subtitle(segment.en, segment.fr, "parallel", fused_score,
                                   hold_duration_seconds=segment.hold_duration_seconds,
                                   seg_id=segment.id,
                                   skip_count=pm_skip)
                state.log_entries.append({
                    "time": time.strftime("%H:%M:%S"),
                    "fr_heard": fr_text[:100],
                    "matched_id": segment.id,
                    "confidence": round(fused_score, 3),
                    "mode": "parallel",
                    "latency_ms": int(transcribe_time * 1000),
                })
                # Cockpit telemetry — use mode="parallel" so post-show
                # comparator can distinguish it from B/B2/B3.
                record_match_event(state, ts=now, mode="parallel",
                                   seg_idx=idx, confidence=fused_score,
                                   skip_count=pm_skip,
                                   transcribe_time_ms=int(transcribe_time * 1000),
                                   fr_text=fr_text)
                if is_strong:
                    # Strong evidence — feed pace history AND re-anchor the
                    # empirical projection (same contract as tier paths).
                    _record_match_for_pace(state, now, idx)
                    _reanchor_on_match(state, now, idx)
                    log.info(f"MATCH [parallel] seg={segment.id} fused={fused_score:.2f} "
                             f"skip={pm_skip} STRONG [{transcribe_time:.1f}s]: "
                             f"{segment.en[:60]}...")
                else:
                    # Weak/medium evidence — accept the match but DON'T
                    # re-anchor projection or feed pace history. The pace
                    # anchor stays pinned to the last STRONG match.
                    log.info(f"MATCH [parallel] seg={segment.id} fused={fused_score:.2f} "
                             f"skip={pm_skip} weak (no re-anchor) "
                             f"[{transcribe_time:.1f}s]: {segment.en[:60]}...")
                return
            else:
                # No fused candidate above threshold — cascade grows.
                state.no_match_count += 1
                _record_no_match_tick(state, now)
                # T1.5 Phase 3c (2026-05-11): feed the BGE smear-query buffer
                # with this NO_MATCH transcript so the next chunk's reranker
                # (if it fires) can build a multi-chunk semantic query.
                try:
                    state._recent_no_match_transcripts.append(fr_text)
                except Exception:
                    pass
                record_no_match_event(state, ts=now,
                                      streak=state.no_match_count,
                                      fr_text=fr_text,
                                      transcribe_time_ms=int(transcribe_time * 1000))
                log.info(f"NO MATCH [parallel] [{transcribe_time:.1f}s] "
                         f"(streak={state.no_match_count}): {fr_text[:60]}...")
                return
        # else: sequential pipeline runs unchanged below

        if state.segments:
            # ── Fix 2B (v5.4): n-gram buffer ──────────────────────────
            # Record this transcription. Keep only those <3s old (fresh).
            state._recent_transcriptions.append((now, fr_text))
            state._recent_transcriptions = [
                (ts, txt) for ts, txt in state._recent_transcriptions[-4:]
                if now - ts <= 3.0
            ]

            # Tier-isolation experiment (2026-05-09 16:00, Joris): when
            # `tier_isolation_mode` ∈ {"t2","t3"}, short-circuit Tier 1 so
            # the chunk falls through to T2/T3 and we can measure each
            # tier's coverage independently. Mode "t1" or "none" runs T1
            # as usual.
            _isolation = CFG.get("tier_isolation_mode", "none")
            if _isolation in ("t2", "t3"):
                single_match = None
            else:
                # T1.5 Phase 1 hook (2026-05-11): when `t1_rerank_enabled`,
                # gather top-K T1 candidates and pass through the (Phase 1
                # no-op) reranker. With the flag OFF — DEFAULT — the
                # legacy `find_match` path runs unchanged so behavior is
                # bit-identical to pre-T1.5 code. See `t1_rerank.py` for
                # the phased rollout plan.
                if CFG.get("t1_rerank_enabled", False):
                    # Phase 2 (closeness prior, 2026-05-11): compute the
                    # empirical expected_seg ONCE here and pass it to the
                    # reranker. The reranker stays decoupled from AppState
                    # (avoids circular imports) and is pure-math testable.
                    # `expected_seg` may be None (no anchor yet) — the
                    # reranker treats that as a no-op identity transform.
                    #
                    # Phase 3c (2026-05-11): when `t1_rerank_bge_enabled` is
                    # on AND `state._bge_reranker` was lazy-loaded at boot
                    # AND the cascade streak meets the streak gate, we pass
                    # the reranker reference and a "smear" query (concat of
                    # last N NO_MATCH transcripts + current). Otherwise we
                    # pass `bge_reranker=None` and the call is identical
                    # to Phase 2's behavior. The streak gate is the
                    # documented mitigation for Phase 3's CPU-contention
                    # risk #1 — BGE inference shares CPU with Parakeet.
                    from t1_rerank import rerank_candidates, _build_smear_query
                    top_k = CFG.get("t1_rerank_top_k", 5)
                    rerank_alpha = CFG.get("t1_rerank_alpha", 0.5)
                    rerank_beta = CFG.get("t1_rerank_beta", 0.5)
                    rerank_tau = CFG.get("t1_rerank_tau", 5.0)
                    expected_seg = _empirical_expected_with_anchor(state, now)
                    # Option X (2026-05-11): when the relax-filters flag
                    # is on, use find_match_topk_relaxed which strips
                    # the match_threshold + adaptive_threshold gates.
                    # T1 becomes a cheap shortlist; the rerank pipeline
                    # (closeness + BGE) is the actual decider. We re-apply
                    # an acceptance gate on the WINNER after rerank.
                    # Default OFF preserves current behavior.
                    if CFG.get("t1_rerank_relax_filters", False):
                        candidates = find_match_topk_relaxed(
                            fr_text, state.segments, state.current_pos, k=top_k
                        )
                    else:
                        candidates = find_match_topk(
                            fr_text, state.segments, state.current_pos, k=top_k
                        )
                    # Phase 3c BGE wiring — flag-gated and streak-gated.
                    bge_enabled = bool(CFG.get("t1_rerank_bge_enabled", False))
                    bge_streak_gate = int(CFG.get("t1_rerank_bge_streak_gate", 3))
                    bge_temperature = float(CFG.get("t1_rerank_bge_temperature", 4.0))
                    bge_weight = float(CFG.get("t1_rerank_bge_weight", 1.0))
                    smear_chunks = int(CFG.get("t1_rerank_smear_chunks", 4))
                    bge_ref = None
                    smear_query = fr_text
                    if (bge_enabled
                            and state._bge_reranker is not None
                            and state.no_match_count >= bge_streak_gate):
                        bge_ref = state._bge_reranker
                        smear_query = _build_smear_query(
                            state, fr_text, n_chunks=smear_chunks
                        )
                    # Phase 3 observability (2026-05-11): when
                    # `t1_rerank_debug_log` is on, capture every rerank
                    # call's full breakdown — smear query, all candidates
                    # with T1 score / closeness / BGE / final, winner-
                    # changed flag. One concise line per call + an
                    # optional JSONL dump for post-hoc analysis.
                    debug_cb = None
                    if CFG.get("t1_rerank_debug_log", False):
                        debug_cb = _make_rerank_debug_callback(state)
                    # T1 preservation (2026-05-11 fix C): capture T1's
                    # top-1 BEFORE rerank so we can prefer it later if
                    # T1 was confident and the reranker didn't disagree
                    # by much. Mitigates "rerank wins on noise" — when
                    # Parakeet output is garbage, BGE's signal is weak;
                    # T1's raw lexical score is more trustworthy.
                    t1_pre_rerank_top = candidates[0] if candidates else None
                    candidates = rerank_candidates(
                        candidates, smear_query, state,
                        expected_seg=expected_seg,
                        alpha=rerank_alpha,
                        beta=rerank_beta,
                        tau=rerank_tau,
                        bge_reranker=bge_ref,
                        bge_temperature=bge_temperature,
                        bge_weight=bge_weight,
                        debug_callback=debug_cb,
                    )
                    single_match = candidates[0] if candidates else None
                    # T1 preservation rule (2026-05-11 fix C):
                    # If T1's pick is high-confidence (raw t1 score >=
                    # threshold) AND it appears in the rerank top-N,
                    # prefer T1's pick over rerank's. T1's optimizations
                    # (B1 rare-token echo, NEIGHBOR_TIEBREAK) are top-1-
                    # only; ignoring them when T1 is confident loses
                    # signal. The reranker remains the decider when T1
                    # is uncertain (low raw score) or when T1's pick
                    # falls outside the rerank top-N (which usually
                    # means BGE strongly disagreed).
                    t1_preserve_score = float(CFG.get(
                        "t1_rerank_t1_preserve_score", 0.55))
                    t1_preserve_top_n = int(CFG.get(
                        "t1_rerank_t1_preserve_top_n", 3))
                    if (t1_pre_rerank_top is not None
                            and t1_pre_rerank_top[1] >= t1_preserve_score
                            and candidates):
                        # Is T1's pick in the rerank top-N?
                        top_n_segs = [s for s, _ in candidates[:t1_preserve_top_n]]
                        if t1_pre_rerank_top[0] in top_n_segs:
                            # Prefer T1's pick. Use its FUSED score
                            # from the rerank output (the candidate
                            # is in the list, find it).
                            t1_seg = t1_pre_rerank_top[0]
                            for s, fused in candidates:
                                if s == t1_seg:
                                    single_match = (s, fused)
                                    break
                    # Option X (2026-05-11): when relax-filters is on,
                    # T1 sent through weak candidates. Re-apply the
                    # acceptance gate on the WINNER ONLY — but using
                    # the FUSED post-rerank score, not raw T1. That way
                    # BGE+closeness can promote a weak T1 candidate IFF
                    # their combined signal is strong enough.
                    if (CFG.get("t1_rerank_relax_filters", False)
                            and single_match is not None):
                        win_seg, win_score = single_match
                        win_skip = win_seg - state.current_pos
                        accept_thr = CFG.get(
                            "t1_rerank_accept_threshold",
                            CFG.get("match_threshold", 0.50)
                        )
                        # Acceptance gate:
                        # - fused score >= accept threshold (the primary
                        #   knob; default 0.35 since 2026-05-11 tune)
                        # - skip>=11 HARD-BLOCK preserved (anti_skip_floor
                        #   returns 1.01 there, no fused score can pass)
                        # We do NOT apply the soft skip-1-10 floor here:
                        # those values (0.55-0.85) are RAW T1 thresholds,
                        # but the fused score is multiplicatively reduced
                        # (T1 × closeness ≤1 × BGE ≤2.0). Comparing fused
                        # to raw-domain floors apples-to-oranges-rejects
                        # legitimate matches. The relaxed path's whole
                        # premise is that closeness+BGE provide better
                        # discrimination than the soft floor.
                        if win_skip >= 11:
                            # Hard-block via the floor's saturation at 1.01.
                            floor = anti_skip_floor(win_skip, state.no_match_count)
                            if win_score < floor:
                                single_match = None
                        if single_match is not None and win_score < accept_thr:
                            single_match = None
                else:
                    single_match = find_match(fr_text, state.segments, state.current_pos)
            single_score = single_match[1] if single_match else 0.0

            # If we have at least one prior fresh transcription, try the
            # concatenation of (prev, current) — Parakeet emits 2-4 word
            # fragments, concat gives the matcher a longer phrase to score.
            # Only accept the concat result if it strictly beats single-score.
            best_match = single_match
            tried_concats = []
            # Tier isolation: skip n-gram concat too when not in T1 mode
            # (the concat path is part of Tier 1's matching).
            if len(state._recent_transcriptions) >= 2 and _isolation not in ("t2", "t3"):
                # Try concat of last 2 and last 3 — pick the best that beats single
                # Deduplicate exactly-repeated fragments (common with sliding ASR)
                for concat_n in (2, 3):
                    if len(state._recent_transcriptions) < concat_n:
                        continue
                    fragments = [t for _, t in state._recent_transcriptions[-concat_n:]]
                    # Skip if any fragment is a prefix/suffix of its neighbour
                    # (e.g. "je casse" + "je casse le carreau" → use the longer only)
                    clean_fragments = []
                    for frag in fragments:
                        if clean_fragments and (
                            frag in clean_fragments[-1] or clean_fragments[-1] in frag
                        ):
                            # Keep the longer
                            if len(frag) > len(clean_fragments[-1]):
                                clean_fragments[-1] = frag
                            continue
                        clean_fragments.append(frag)
                    if len(clean_fragments) < 2:
                        continue
                    concat_text = " ".join(clean_fragments)
                    if concat_text == fr_text:  # no new info
                        continue
                    tried_concats.append(concat_text)
                    concat_match = find_match(concat_text, state.segments, state.current_pos)
                    if concat_match and concat_match[1] > single_score + 0.05:
                        # Concat wins decisively (5 pts of conf above single)
                        log.info(
                            f"NGRAM_BUFFER hit: concat of {concat_n} frags scored "
                            f"{concat_match[1]:.2f} vs single {single_score:.2f} — "
                            f"using concat match seg={concat_match[0]}"
                        )
                        best_match = concat_match
                        single_score = concat_match[1]

            match = best_match
            if match:
                idx, confidence = match
                skip_count = idx - state.current_pos

                # ── Echo guard (v5.3.1) ───────────────────────────────
                # Reject forward skips where the transcription is essentially
                # an echo of the JUST-MATCHED segment. Case in point:
                #   22:13:01  MATCH seg=22 "Le soir du second jour, je suis repris"
                #   22:13:02  FR   "Bonjour, je suis repris"
                #   22:13:02  → matcher picked seg=25 (skip=2) because
                #                "je suis repris" also appears at end of seg 25
                # The phrase is a TRAILING echo of seg 22's end, not a jump
                # to seg 25. Rule: if the transcription's meaningful tokens
                # (non-stopword) are ≥70% contained in the last-matched seg,
                # AND skip >= 1, AND the echo isn't a distinctive word of
                # the candidate, REJECT as echo.
                if (skip_count >= 1
                        and state.current_pos > 0
                        and state.after_goto == 0):
                    last_idx = state.current_pos - 1
                    last_seg = state.segments[last_idx]
                    cand_seg_check = state.segments[idx]
                    if not last_seg._normalized:
                        last_seg.fr_lower = normalize_text(last_seg.fr)
                        last_seg.fr_tokens = set(last_seg.fr_lower.split())
                        last_seg._normalized = True
                    if not cand_seg_check._normalized:
                        cand_seg_check.fr_lower = normalize_text(cand_seg_check.fr)
                        cand_seg_check.fr_tokens = set(cand_seg_check.fr_lower.split())
                        cand_seg_check._normalized = True

                    # French stopwords worth ignoring (appear everywhere)
                    _STOP = {"le","la","les","un","une","des","de","du","d'",
                             "je","tu","il","elle","on","nous","vous","ils","elles",
                             "me","te","se","lui","y","en","ne","pas","plus",
                             "est","suis","es","sont","été","à","au","aux",
                             "ce","ces","cette","mon","ma","mes","son","sa","ses",
                             "et","ou","mais","si","que","qui","c'est"}
                    def _clean(tok):
                        return tok.strip(".,;:!?\"'«»-–—")
                    fr_lower_local = normalize_text(fr_text)
                    trans_clean = {_clean(t) for t in fr_lower_local.split() if _clean(t)}
                    trans_content = trans_clean - _STOP

                    last_clean = {_clean(t) for t in last_seg.fr_tokens if _clean(t)}
                    cand_clean = {_clean(t) for t in cand_seg_check.fr_tokens if _clean(t)}

                    if trans_content:
                        # "Driver tokens": content words shared with the candidate —
                        # these are what caused the candidate to win the match.
                        drivers = trans_content & cand_clean
                        # If ALL of those driver tokens are ALSO in the last-matched
                        # seg, the match is driven by words that could equally be an
                        # echo of the previous seg. No distinctive new content → echo.
                        drivers_new = drivers - last_clean  # drivers unique to cand
                        if drivers and not drivers_new:
                            log.info(
                                f"ECHO blocked: skip={skip_count} to seg={cand_seg_check.id} "
                                f"rejected — driver tokens {sorted(drivers)[:5]} all appear "
                                f"in just-matched seg={last_seg.id}; no distinctive new word from "
                                f"seg={cand_seg_check.id} in transcription"
                            )
                            state.no_match_count += 1
                            _record_no_match_tick(state, time.monotonic())
                            return

                # Anti-skip protection: don't jump ahead unless we're
                # confident. The post-goto window has its own (separate)
                # leniency — the actor is finding their place after a
                # manual jump, so we accept smaller skips freely. The
                # steady-state path uses anti_skip_floor(skip, cascade)
                # which decays the per-tier floor toward SOFT_FLOOR=0.55
                # as cascade depth grows from 0 to 20 (see Change A in
                # MATCHER_TUNING_V1_SPEC.md). The single curve replaces
                # the old NORMAL / RELAX_SKIP / STALE_RELAX three-way
                # split — cascade depth now encodes everything those
                # modes used to gate on.
                if state.after_goto > 0:
                    min_conf_for_skip = 0.0 if skip_count <= 3 else 0.45
                    state.after_goto -= 1
                else:
                    min_conf_for_skip = anti_skip_floor(
                        skip_count, state.no_match_count
                    )

                if confidence < min_conf_for_skip:
                    log.info(f"WEAK SKIP blocked: seg={state.segments[idx].id} skip={skip_count} conf={confidence:.2f} (need {min_conf_for_skip:.2f})")
                    # Still counts as a no-match for decay purposes — we rejected the match.
                    state.no_match_count += 1
                    _record_no_match_tick(state, time.monotonic())
                    return  # v5.4 bug-fix — previously the match kept flowing and fired anyway
                # Anti-prefix-collision throttle: when several segments share a
                # prefix (e.g. seg 38/39/40 all start "Dix-neuf..."), overlapping
                # sliding windows can match each one in turn within the same
                # ~1.5s of speech, "skipping 3 at once".
                #
                # Fix B (v5.3.1): make the guard TEXT-AWARE.
                # Previously we blocked any skip≤1 match firing <600ms after the
                # previous match. That penalizes LEGIT fast monologue where the
                # actor genuinely moves from seg N to seg N+1 in under a second
                # and the text is completely different. The old guard produced
                # "throttles a bit when I speak fast, and misses lines".
                #
                # New rule: block ONLY IF the new candidate shares substantial
                # token overlap with the just-matched segment (Jaccard ≥ 0.55
                # on French tokens). High overlap → same audio being re-matched
                # through the rolling window. Low overlap → legit forward move,
                # allow it even at sub-600ms cadence.
                elif (skip_count <= 1
                      and state.last_match_ts > 0
                      and (now - state.last_match_ts) < 0.6
                      and state.after_goto == 0
                      and state.current_pos > 0):
                    # Compute token Jaccard between last-matched seg and candidate
                    last_idx = state.current_pos - 1
                    last_seg = state.segments[last_idx]
                    cand_seg = state.segments[idx]
                    # Make sure both are normalized
                    if not last_seg._normalized:
                        last_seg.fr_lower = normalize_text(last_seg.fr)
                        last_seg.fr_tokens = set(last_seg.fr_lower.split())
                        last_seg._normalized = True
                    if not cand_seg._normalized:
                        cand_seg.fr_lower = normalize_text(cand_seg.fr)
                        cand_seg.fr_tokens = set(cand_seg.fr_lower.split())
                        cand_seg._normalized = True
                    if last_seg.fr_tokens and cand_seg.fr_tokens:
                        inter = len(last_seg.fr_tokens & cand_seg.fr_tokens)
                        union = len(last_seg.fr_tokens | cand_seg.fr_tokens)
                        jaccard = inter / union if union else 0.0
                    else:
                        jaccard = 0.0
                    if jaccard >= 0.55:
                        log.info(
                            f"PREFIX_COLLISION blocked: seg={cand_seg.id} skip={skip_count} "
                            f"fired {now - state.last_match_ts:.2f}s after seg={last_seg.id} "
                            f"— tokens overlap {jaccard:.2f} (likely same audio re-match)"
                        )
                    else:
                        # Low overlap: legit fast progression, allow it
                        log.info(
                            f"FAST_ADVANCE: seg={cand_seg.id} skip={skip_count} only "
                            f"{now - state.last_match_ts:.2f}s after seg={last_seg.id}, "
                            f"but token overlap {jaccard:.2f} < 0.55 — allowing"
                        )
                        segment = state.segments[idx]
                        for i in range(state.current_pos, idx + 1):
                            state.segments[i].spoken = True
                        state.current_pos = idx + 1
                        state.fallback_timer = 0.0
                        state.no_match_count = 0
                        state.last_match_ts = now
                        broadcast_subtitle(segment.en, segment.fr, "B", confidence,
                                           hold_duration_seconds=segment.hold_duration_seconds,
                                           seg_id=segment.id,
                                           skip_count=skip_count)
                        state.log_entries.append({
                            "time": time.strftime("%H:%M:%S"),
                            "fr_heard": fr_text[:100],
                            "matched_id": segment.id,
                            "confidence": round(confidence, 3),
                            "mode": "B",
                            "latency_ms": int(transcribe_time * 1000),
                        })
                        # Step 3 (2026-05-05): record this Tier 1 match for the
                        # show-start detector + live pace estimator. Tier 2 and
                        # manual gotos do NOT feed this — only honest forward
                        # progress drives pace.
                        _record_match_for_pace(state, now, idx)
                        # T2 (2026-05-05): cockpit telemetry
                        record_match_event(state, ts=now, mode="B",
                                            seg_idx=idx, confidence=confidence,
                                            skip_count=skip_count,
                                            transcribe_time_ms=int(transcribe_time * 1000),
                                            fr_text=fr_text)
                        # Joris (2026-05-06): re-anchor empirical projection
                        # on every match so the cockpit's expected_seg always
                        # tracks reality.
                        _reanchor_on_match(state, now, idx)
                        log.info(f"MATCH [B] seg={segment.id} conf={confidence:.2f} skip={skip_count} [{transcribe_time:.1f}s]: {segment.en[:60]}...")
                        return
                else:
                    segment = state.segments[idx]
                    for i in range(state.current_pos, idx + 1):
                        state.segments[i].spoken = True
                    state.current_pos = idx + 1
                    state.fallback_timer = 0.0

                    # Match success: reset decay tracking
                    state.no_match_count = 0
                    state.last_match_ts = now

                    broadcast_subtitle(segment.en, segment.fr, "B", confidence,
                                       hold_duration_seconds=segment.hold_duration_seconds,
                                       seg_id=segment.id,
                                       skip_count=skip_count)

                    state.log_entries.append({
                        "time": time.strftime("%H:%M:%S"),
                        "fr_heard": fr_text[:100],
                        "matched_id": segment.id,
                        "confidence": round(confidence, 3),
                        "mode": "B",
                        "latency_ms": int(transcribe_time * 1000),
                    })
                    # Step 3 (2026-05-05): record this Tier 1 match for the
                    # show-start detector + live pace estimator. Tier 2 and
                    # manual gotos do NOT feed this.
                    _record_match_for_pace(state, now, idx)
                    # T2 (2026-05-05): cockpit telemetry
                    record_match_event(state, ts=now, mode="B",
                                        seg_idx=idx, confidence=confidence,
                                        skip_count=skip_count,
                                        transcribe_time_ms=int(transcribe_time * 1000),
                                        fr_text=fr_text)
                    # Joris (2026-05-06): re-anchor empirical projection
                    # on every match so cockpit's expected_seg tracks reality.
                    _reanchor_on_match(state, now, idx)
                    log.info(f"MATCH [B] seg={segment.id} conf={confidence:.2f} skip={skip_count} [{transcribe_time:.1f}s]: {segment.en[:60]}...")
                    return

        # ── Tier 2: semantic fallback ────────────────────────────
        # Tier 1 (string matcher) returned None. If the matcher has been stuck
        # for N consecutive chunks, suspect paraphrase/ASR drift and try a
        # semantic embedding match. Wider window than Tier 1 to catch short
        # forward skips the literal matcher rejected.
        # Tier-isolation experiment: in mode "t1" skip T2 entirely; in mode
        # "t2" run T2 every chunk (no streak gate); in mode "t3" skip T2 so
        # T3 gets sole shot at the chunk.
        if _isolation == "t1":
            _t2_can_fire = False
        elif _isolation == "t2":
            _t2_can_fire = True  # fire every chunk
        elif _isolation == "t3":
            _t2_can_fire = False  # T3 gets sole shot
        else:
            _t2_can_fire = state.no_match_count >= emb_tier2.TIER2_MIN_NO_MATCH_STREAK
        if (HAS_TIER2 and emb_tier2 is not None and emb_tier2.is_enabled()
                and _t2_can_fire
                and state.segments):
            already_spoken = {i for i, s in enumerate(state.segments) if s.spoken}
            # Dynamic Tier 2 max_skip — grows segment-by-segment past the
            # Tier 2 gate so the matcher's reach faithfully tracks "how
            # stuck am I" (2026-05-05 evening, Joris's vision).
            dyn_max_skip = dynamic_tier2_max_skip(state)
            # Change C (2026-05-08): pass T2_BASE as the scan floor so the
            # widest set of candidates is admitted; the per-candidate
            # distance ramp is applied below to the returned best match.
            #
            # Cascade decay (2026-05-11): apply temporal_decay_floor so the
            # scan floor and ramp base relax as no_match_count grows. T2
            # fires at cascade>=tier2_min_no_match_streak (3) and stops
            # firing past EMERGENCY_THRESHOLD (25); inside that band the
            # decay smoothly walks the floor from T2_BASE toward
            # soft_floor=0.50. Mirrors T1's anti_skip_floor — fixes the
            # accidental gap where T2 was MORE selective than T1 deep into
            # a cascade. Gated by tier_threshold_decay_enabled.
            _t2_decayed_base = temporal_decay_floor(
                T2_BASE, state.no_match_count
            )
            tier2 = emb_tier2.tier2_match(
                fr_text,
                current_pos=state.current_pos,
                total_segments=len(state.segments),
                already_spoken=already_spoken,
                max_skip_override=dyn_max_skip,
                threshold_override=_t2_decayed_base,
            )
            if tier2:
                idx, similarity = tier2
                # Change C: apply per-candidate distance ramp.
                # `far` = the dynamic max skip — that's how far ahead of
                # current_pos Tier 2 will admit a candidate. Backward
                # candidates (rare for Tier 2 since the actor advances)
                # use the base threshold by the helper's contract.
                # 2026-05-11: ramp base is the cascade-decayed value so a
                # near-anchor candidate at deep cascade is accepted at the
                # soft floor; far_cap is unchanged.
                _t2_distance = idx - state.current_pos
                _t2_ramp_thr = adaptive_tier_threshold(
                    base=_t2_decayed_base,
                    far_cap=T2_FAR_CAP,
                    distance=_t2_distance if _t2_distance >= 0 else -1,
                    inside=T2_INSIDE_DISTANCE,
                    far=max(int(dyn_max_skip), T2_INSIDE_DISTANCE + 1),
                )
                if similarity < _t2_ramp_thr:
                    log.info(
                        f"TIER2_RAMP_REJECT: seg={idx} sim={similarity:.2f} "
                        f"< ramp_thr={_t2_ramp_thr:.2f} "
                        f"(distance={_t2_distance}, far={dyn_max_skip})"
                    )
                    tier2 = None
            if tier2:
                idx, similarity = tier2
                segment = state.segments[idx]
                # Capture skip BEFORE updating current_pos so stack-mode context
                # knows how many segs were jumped.
                tier2_skip = idx - state.current_pos
                # Mark any skipped segments as spoken (same contract as Tier 1).
                for i in range(state.current_pos, idx + 1):
                    state.segments[i].spoken = True
                state.current_pos = idx + 1
                state.fallback_timer = 0.0

                # Match success: reset decay tracking
                state.no_match_count = 0
                state.last_match_ts = time.monotonic()

                # Mode='B2' so operator display can visually distinguish Tier 2
                broadcast_subtitle(segment.en, segment.fr, "B2", similarity,
                                   hold_duration_seconds=segment.hold_duration_seconds,
                                   seg_id=segment.id,
                                   skip_count=tier2_skip)

                state.log_entries.append({
                    "time": time.strftime("%H:%M:%S"),
                    "fr_heard": fr_text[:100],
                    "matched_id": segment.id,
                    "confidence": round(similarity, 3),
                    "mode": "B2",
                    "latency_ms": int(transcribe_time * 1000),
                })
                # T2 (2026-05-05): cockpit telemetry
                _now2 = time.monotonic()
                record_match_event(state, ts=_now2, mode="B2",
                                    seg_idx=idx, confidence=similarity,
                                    skip_count=tier2_skip,
                                    transcribe_time_ms=int(transcribe_time * 1000),
                                    fr_text=fr_text)
                # Joris (2026-05-06): re-anchor empirical projection on
                # every match so cockpit's expected_seg tracks reality.
                _reanchor_on_match(state, _now2, idx)
                log.info(f"MATCH [B2-semantic] seg={segment.id} sim={similarity:.2f} [{transcribe_time:.1f}s]: {segment.en[:60]}...")
                return

        # ── Tier 3: emergency rescue (Step 5, 2026-05-05) ────────
        # Tier 1 missed AND Tier 2 missed (or its skip cap blocked it). If
        # the matcher has been deeply stuck for many chunks, the actor has
        # likely advanced beyond Tier 2's TIER2_MAX_SKIP=6 reach. Use the
        # show-start anchor + live pace estimate to scan a wider window
        # around the time-derived expected_seg.
        # Tier-isolation experiment: skip T3 in modes "t1" or "t2".
        # tier3_enabled flag (operator request, 2026-05-17): hard disable T3
        # so no rescue jumps ever fire. Operator does manual GOTO instead.
        if _isolation in ("t1", "t2") or not CFG.get("tier3_enabled", True):
            rescue = None
        else:
            rescue = try_emergency_rescue(state, fr_text, time.monotonic())
        if rescue is not None:
            idx, similarity = rescue
            segment = state.segments[idx]
            tier3_skip = idx - state.current_pos
            # Mark any skipped segments as spoken (same contract as Tier 1+2)
            for i in range(state.current_pos, idx + 1):
                state.segments[i].spoken = True
            state.current_pos = idx + 1
            state.fallback_timer = 0.0
            state.no_match_count = 0
            state.last_match_ts = time.monotonic()
            # NOTE: do NOT call _record_match_for_pace here — emergency
            # rescues are leaps, same reasoning as Tier 2: feeding the leap
            # into _pace_history would distort the live pace estimate.
            broadcast_subtitle(segment.en, segment.fr, "B3", similarity,
                               hold_duration_seconds=segment.hold_duration_seconds,
                               seg_id=segment.id,
                               skip_count=tier3_skip)
            state.log_entries.append({
                "time": time.strftime("%H:%M:%S"),
                "fr_heard": fr_text[:100],
                "matched_id": segment.id,
                "confidence": round(similarity, 3),
                "mode": "B3",
                "latency_ms": int(transcribe_time * 1000),
            })
            # T2 (2026-05-05): cockpit telemetry — both the match event AND
            # the rescue event (rescue_events tracks the rescue itself; the
            # corresponding match_event with mode=B3 lets the script ribbon
            # see where we jumped to)
            _now3 = time.monotonic()
            record_match_event(state, ts=_now3, mode="B3",
                                seg_idx=idx, confidence=similarity,
                                skip_count=tier3_skip,
                                transcribe_time_ms=int(transcribe_time * 1000),
                                fr_text=fr_text)
            # Joris (2026-05-06): re-anchor empirical projection on
            # every match so cockpit's expected_seg tracks reality.
            _reanchor_on_match(state, _now3, idx)
            log.info(f"MATCH [B3-rescue] seg={segment.id} sim={similarity:.2f} skip={tier3_skip} [{transcribe_time:.1f}s]: {segment.en[:60]}...")
            return

        # No match — log but don't display (Option A disabled — too unreliable)
        state.no_match_count += 1
        _record_no_match_tick(state, time.monotonic())
        # T1.5 Phase 3c (2026-05-11): feed the BGE smear-query buffer
        # with this NO_MATCH transcript so the next chunk's reranker
        # (if it fires) can build a multi-chunk semantic query.
        try:
            state._recent_no_match_transcripts.append(fr_text)
        except Exception:
            pass
        # T2 (2026-05-05): cockpit telemetry
        record_no_match_event(state, ts=time.monotonic(),
                                streak=state.no_match_count,
                                fr_text=fr_text,
                                transcribe_time_ms=int(transcribe_time * 1000))
        log.info(f"NO MATCH [{transcribe_time:.1f}s] (streak={state.no_match_count}): {fr_text[:60]}...")

# ── WebSocket + Broadcast ────────────────────────────────────────
remote_audio_buffer = []
REMOTE_CHUNK_THRESHOLD = 16000 * 4

async def ws_handler(request):
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    state.websocket_clients.add(ws)
    log.info(f"Client connected (total: {len(state.websocket_clients)})")
    try:
        # Send a "state" welcome — same fields as a subtitle but with type='state',
        # so display.html can populate metadata WITHOUT resetting its fade timer.
        # (Previously we sent type='subtitle' here, which made every reconnect look
        # like a fresh match and indefinitely cancelled the fade-out.)
        # Tier 2 status — 'N/A' if model not loaded, else ON/OFF per user flag.
        # operator.html renders this as a coloured badge; display.html ignores it.
        tier2_available = bool(HAS_TIER2 and emb_tier2 is not None and emb_tier2.is_available())
        tier2_active = bool(tier2_available and emb_tier2.is_enabled())
        await ws.send_json({
            "type": "state",
            "en": state.current_subtitle,
            "fr": state.current_fr,
            "mode": state.mode,
            "confidence": state.confidence,
            "scene": CFG["scenes"][state.current_scene]["name"] if state.current_scene < len(CFG["scenes"]) else "",
            "position": state.current_pos,
            "total": len(state.segments),
            "tier2_available": tier2_available,
            "tier2_active": tier2_active,
            "tier2_enabled": bool(CFG.get("tier2_enabled", True)),
            "tier2_threshold": float(CFG.get("tier2_threshold", 0.72)),
            # Step 1 (2026-05-05): expose currently-effective values of the
            # newly-tunable knobs so the operator panel can render the sliders
            # at the right initial position on first connect.
            "match_window_forward": int(CFG.get("match_window_forward", 15)),
            "match_window_backward": int(CFG.get("match_window_backward", 3)),
            # 2026-05-11 Step 3 reform: tier2_max_skip default bumped 6→15.
            "tier2_max_skip": int(CFG.get("tier2_max_skip", 15)),
            "tier2_min_no_match_streak": int(CFG.get("tier2_min_no_match_streak", 3)),
            # Cockpit show-clock origin (2026-05-05 evening). Cockpit
            # clock = 0 until show_started_at is set (Step 3 SHOW_STARTED
            # fires); after that, clock = (latest_ts - show_started_at).
            "show_started_at": state.show_started_at,  # None before show start
            "show_start_seg": state.show_start_seg,
            # Script Editor v1 Phase 2 (2026-05-11): structural edits
            # (split/merge) set state._restart_required = True. Surface
            # it on the welcome envelope so a reloading script-edit page
            # immediately sees the pending-restart state.
            "restart_required": bool(getattr(state, "_restart_required", False)),
        })
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.TEXT:
                try:
                    handle_operator_command(json.loads(msg.data))
                except json.JSONDecodeError:
                    pass
            elif msg.type == aiohttp.WSMsgType.BINARY:
                handle_remote_audio(msg.data)
            elif msg.type == aiohttp.WSMsgType.ERROR:
                break
    finally:
        state.websocket_clients.discard(ws)
        log.info(f"Client disconnected (remaining: {len(state.websocket_clients)})")
    return ws

def handle_remote_audio(data: bytes):
    """Handle audio frames from a browser mic (mic.html or operator inline mic).

    Previously this used a naive 4s fixed-buffer chunker — every 4 seconds we'd
    dump audio at the worker regardless of whether the actor was mid-word, mid-
    sentence, or silent. That created two pathologies:

    1. **Mid-utterance cuts** that hurt transcription accuracy (Parakeet works
       best on full utterances bounded by silence).
    2. **High latency**: even if the actor finished a sentence in 1.5s, we'd wait
       another 2.5s for the buffer to fill before sending.

    Now we feed the remote audio through the SAME StreamingAudioPipeline used
    for the local sounddevice mic. That pipeline:
      - detects silence pauses (server-side energy gate)
      - sends chunks on natural sentence breaks (silence_trigger_s = 0.8s)
      - falls back to a forced send only if the buffer fills (max_buffer_s = 4s)
      - broadcasts audio_level for the operator's level meter

    Net result: remote-mic and local-mic paths now behave identically, and
    The deployment is bullet-proofed against the case where ARM64
    Python lacks a sounddevice wheel and silently falls back to browser mic.
    """
    if len(data) < 2 or data[0] != 0x01:
        return
    int16_array = np.frombuffer(data[1:], dtype=np.int16)
    float32_array = int16_array.astype(np.float32) / 32768.0
    if float32_array.size == 0:
        return

    # ── Exclusive mic mode ──
    # Pause the local sounddevice stream when browser audio arrives.
    # Without this, BOTH the local mic and the browser mic feed the same
    # StreamingAudioPipeline buffer, producing mixed/corrupted audio and
    # garbled transcriptions.
    now_mono = time.monotonic()
    state._remote_last_ts = now_mono
    if state._local_stream and not state._local_paused:
        try:
            state._local_stream.stop()
            state._local_paused = True
            # Flush the pipeline buffer so leftover local-mic audio doesn't
            # contaminate the first browser-mic chunk.
            streaming = getattr(state, '_streaming', None)
            if streaming:
                with streaming.lock:
                    streaming.buffer = []
                    streaming.silence_counter = 0
                    streaming.speech_detected = False
            log.info("Local mic paused — browser mic took over (exclusive mode)")
        except Exception as e:
            log.warning(f"Failed to pause local mic: {e}")

    streaming = getattr(state, '_streaming', None)
    if streaming is not None:
        # The smart pipeline expects ~100ms blocks (matches local sounddevice
        # callback granularity). Browser sends ~250ms chunks — split them so
        # the energy gate + audio_level broadcast tick at the same cadence as
        # local mic, and the buffer-trigger logic behaves identically.
        block_size = int(CFG.get("sample_rate", 16000) * 0.1)  # 100ms
        for i in range(0, len(float32_array), block_size):
            streaming.feed(float32_array[i:i + block_size])
        # R1: feed recorder with the FULL chunk (one feed per browser chunk
        # is more efficient than per-block, and FLAC encoder handles any
        # buffer size). Same isolation: never raises, self-disables on error.
        recorder = getattr(state, '_recorder', None)
        if recorder is not None:
            recorder.feed(float32_array)
    else:
        # Fallback (shouldn't happen post-init): old naive 4s buffer.
        global remote_audio_buffer
        remote_audio_buffer.extend(float32_array.tolist())
        if len(remote_audio_buffer) >= REMOTE_CHUNK_THRESHOLD:
            chunk = np.array(remote_audio_buffer[:REMOTE_CHUNK_THRESHOLD], dtype=np.float32)
            remote_audio_buffer = remote_audio_buffer[REMOTE_CHUNK_THRESHOLD:]
            if state._pipeline:
                state._pipeline.submit(chunk)

def handle_operator_command(cmd: dict):
    action = cmd.get("action")
    if action == "next_scene":
        state.current_scene = min(state.current_scene + 1, len(CFG["scenes"]) - 1)
        log.info(f"Scene: {CFG['scenes'][state.current_scene]['name']}")
    elif action == "prev_scene":
        state.current_scene = max(state.current_scene - 1, 0)
        log.info(f"Scene: {CFG['scenes'][state.current_scene]['name']}")
    elif action == "advance":
        if state.current_pos < len(state.segments):
            state.segments[state.current_pos].spoken = True
            state.current_pos += 1
            if state.current_pos < len(state.segments):
                s = state.segments[state.current_pos]
                broadcast_subtitle(s.en, s.fr, "manual", 1.0,
                                   hold_duration_seconds=s.hold_duration_seconds,
                                   seg_id=s.id)
    elif action == "retreat":
        if state.current_pos > 0:
            state.current_pos -= 1
            state.segments[state.current_pos].spoken = False
            s = state.segments[state.current_pos]
            broadcast_subtitle(s.en, s.fr, "manual", 1.0,
                               hold_duration_seconds=s.hold_duration_seconds,
                               seg_id=s.id)
    elif action == "pause":
        # Joris (2026-05-06): pause = stop-the-world. The pause button has
        # to actually freeze the projection, not just the cockpit display.
        #
        # Pause OFF → ON: stash monotonic now in _paused_at. Audio matching
        #   already early-returns on state.paused (StreamingAudioPipeline.feed,
        #   line ~2479) so no transcription happens during pause. The
        #   projection helpers also see paused=True via the periodic-tick
        #   guard added below, so they emit nothing.
        #
        # Pause ON → OFF: compute elapsed pause duration, slide every
        #   monotonic-anchor field forward by that delta. Net effect: the
        #   pause window is invisible to all downstream projections — on
        #   resume, expected_seg picks up exactly where it was at pause time.
        was_paused = state.paused
        state.paused = not state.paused
        now = time.monotonic()
        if state.paused and not was_paused:
            # Pause OFF → ON
            state._paused_at = now
            log.info("Paused: True (stop-the-world)")
        elif (not state.paused) and was_paused:
            # Pause ON → OFF: shift all monotonic anchors forward
            paused_at = state._paused_at if state._paused_at is not None else now
            delta = max(0.0, now - paused_at)
            if state.show_started_at is not None:
                state.show_started_at += delta
            if state._projection_anchor_at is not None:
                state._projection_anchor_at += delta
            if state.last_match_ts:
                state.last_match_ts += delta
            if state._last_emergency_rescue_at is not None:
                state._last_emergency_rescue_at += delta
            state._paused_at = None
            log.info(f"Paused: False (resume after {delta:.2f}s — anchors shifted)")
        else:
            log.info(f"Paused: {state.paused}")
    elif action == "clear":
        broadcast_subtitle("", "", state.mode, 0.0)
    elif action == "reset_to_start":
        # "— Début —" in operator: reset state to seg 0 WITHOUT broadcasting
        # seg 0's text. Follow-up 'clear' action from the client fades any
        # residual display. Previously operator sent goto(0)+clear, which
        # flashed seg 0 for ~50ms before the clear arrived.
        state.current_pos = 0
        for i in range(len(state.segments)):
            state.segments[i].spoken = False
        if hasattr(state, '_streaming') and state._streaming:
            state._streaming.speech_buffer = np.array([], dtype=np.float32)
        state.after_goto = 3
        state.no_match_count = 0
        # 2026-05-11 (Joris): clear ALL anchors so the GOTO tile shows
        # "no timer running, no drift" — true pre-show state. Previously
        # last_match_ts was set to now_mono and _projection_anchor stayed
        # populated from the previous run, so the operator panel
        # immediately showed a running timer + drift on the GOTO tile
        # after pressing "— Début —". Setting last_match_ts=0.0 matches
        # the pre-anchor sentinel used elsewhere
        # (seconds_since_last_match: server.py:1916 — `if last_ts > 0.0`
        # returns None when 0, which the GOTO tile renders as "—").
        state.last_match_ts = 0.0
        state._projection_anchor_at = None
        state._projection_anchor_seg = None
        state._recent_broadcasts = []
        state._visible_on_client = set()
        # Step 2 (2026-05-05): clear show-start tracking on full reset.
        # Operator pressed "— Début —" — they're starting over, so the previous
        # show's pace data and start-anchor must NOT bleed into the new run.
        state.show_started_at = None
        state.show_start_seg = None
        state._pace_history = []
        state._emergency_rescue_count = 0
        log.info("RESET_TO_START: position=0, flags cleared, no broadcast")
    elif action == "toggle_local_mic":
        # Operator toggle: pause/resume the local sounddevice stream.
        enabled = cmd.get("enabled", True)
        if state._local_stream:
            try:
                streaming = getattr(state, '_streaming', None)
                if enabled and state._local_paused:
                    # Flush buffer (may contain stale audio from browser mic)
                    if streaming:
                        with streaming.lock:
                            streaming.buffer = []
                            streaming.silence_counter = 0
                            streaming.speech_detected = False
                    state._local_stream.start()
                    state._local_paused = False
                    log.info("Local mic resumed (operator toggle)")
                elif not enabled and not state._local_paused:
                    state._local_stream.stop()
                    state._local_paused = True
                    # Flush buffer
                    if streaming:
                        with streaming.lock:
                            streaming.buffer = []
                            streaming.silence_counter = 0
                            streaming.speech_detected = False
                    log.info("Local mic paused (operator toggle)")
            except Exception as e:
                log.warning(f"toggle_local_mic failed: {e}")
        else:
            log.info("toggle_local_mic: no local stream available")
    elif action == "goto":
        idx = cmd.get("index", 0)
        if 0 <= idx < len(state.segments):
            old_pos = state.current_pos
            state.current_pos = idx
            # Reset ALL segments from target onward (forward reset)
            for i in range(idx, len(state.segments)):
                state.segments[i].spoken = False
            # Also reset segments between new and old position if jumping backward
            # (these might have been marked spoken and would block the search window)
            if idx < old_pos:
                for i in range(idx, min(old_pos + 1, len(state.segments))):
                    state.segments[i].spoken = False
            # Clear any stale transcription buffer to avoid ghost matches
            if hasattr(state, '_streaming') and state._streaming:
                state._streaming.speech_buffer = np.array([], dtype=np.float32)
            state.after_goto = 3  # Relax anti-skip for next 3 matches
            state.no_match_count = 0  # Clear cascade state after manual jump
            state.last_match_ts = time.monotonic()
            # Step 3 (2026-05-05): a manual goto invalidates the pace buffer —
            # the leap is not honest forward progress and would skew the
            # live pace estimate.
            state._pace_history = []
            # Joris (2026-05-05 evening): manual GOTO becomes the new
            # ANCHOR for the empirical projection. The actor is at seg
            # `idx` right now — recalibrate show_started_at so the
            # empirical lookup returns `idx` for the current wall-clock
            # moment. This way the rescue / cockpit see "expected seg"
            # = idx immediately after the goto, instead of being off by
            # whatever drift accumulated.
            #
            # Joris (2026-05-06 morning, third refactor): manual GOTO and
            # voice match (Tier 1/2/3) follow IDENTICAL re-anchor logic —
            # `_reanchor_on_match` updates both the projection anchor
            # (_projection_anchor_at + _seg) AND the show clock
            # (show_started_at = now - pace_table[seg]). Special cases
            # (GOTO 0 with no pace_table, sparse table closest-seg lookup)
            # all live inside the helper now. See _reanchor_on_match
            # docstring for the full rationale.
            now_mono = time.monotonic()
            # GOTO 0 special case (2026-05-11, Joris): treat as PRE-SHOW.
            # Actor hasn't started yet — they're about to deliver seg 0
            # but haven't spoken. Clock + anchors must stay cleared. The
            # FIRST successful match (actor speaks seg 0 / seg 1) will
            # anchor everything via _reanchor_on_match.
            #
            # We DO still broadcast seg 0's text (further down) so the
            # operator/audience preview can see the upcoming first line —
            # that's the difference vs "— Début —" reset_to_start (silent).
            #
            # For idx > 0, normal re-anchor logic: the operator is
            # telling us "actor is HERE right now" so we anchor the
            # clock to that seg.
            if idx == 0:
                state.show_started_at = None
                state.show_start_seg = None
                state._projection_anchor_at = None
                state._projection_anchor_seg = None
                state.last_match_ts = 0.0
                log.info(
                    "GOTO 0: pre-show state — clock/anchors cleared, "
                    "seg 0 text will broadcast for preview"
                )
            else:
                _reanchor_on_match(state, now_mono, idx)
                log.info(
                    f"GOTO re-anchor: projection + show clock anchored at "
                    f"monotonic({now_mono:.1f}) seg={idx}"
                )
            # skip_count for context: how many segs "skipped" by the manual
            # jump. Negative (backward goto) naturally suppressed by the
            # `skip_count >= 2` gate in broadcast_subtitle.
            goto_skip = idx - old_pos
            log.info(f"GOTO: jumped to segment {idx} (was at {old_pos})")
            tgt = state.segments[idx]
            broadcast_subtitle(tgt.en, tgt.fr, "manual", 1.0,
                               hold_duration_seconds=tgt.hold_duration_seconds,
                               seg_id=tgt.id,
                               skip_count=goto_skip)
            # Fix B (v5.6, 2026-04-22 evening): clear history AFTER the
            # broadcast. Previously this ran BEFORE broadcast_subtitle, which
            # made Case B's `state._recent_broadcasts` guard falsy and (with
            # old Fix-A gating) suppressed Case A too. broadcast_subtitle has
            # now appended tgt to _recent_broadcasts; we keep only that last
            # entry so a fast-subsequent match can still trigger Case B, but
            # pre-jump scene lines are discarded.
            state._recent_broadcasts = state._recent_broadcasts[-1:]
    elif action == "setting":
        key = cmd.get("key")
        value = cmd.get("value")
        if key and value is not None:
            # T3 (2026-05-05): cockpit telemetry — capture old value
            # BEFORE any branch mutates CFG. record_settings_change
            # no-ops if old==new so duplicate slider events are harmless.
            try:
                _old_for_telem = CFG.get(key, None)
                # A few keys live on streaming/state objects, not CFG; cover
                # the ones the matcher cockpit cares about most.
                if key == "fade_delay":
                    _old_for_telem = CFG.get("fade_delay_s")
                elif key == "fade_duration":
                    _old_for_telem = CFG.get("fade_duration_s")
                elif key == "min_display":
                    _old_for_telem = CFG.get("min_display_s")
            except Exception:
                _old_for_telem = None
            # Update runtime config
            if key == "vad_threshold":
                CFG["vad_threshold"] = float(value)
                log.info(f"Setting: VAD threshold = {value}")
            elif key == "match_threshold":
                CFG["match_threshold"] = float(value)
                log.info(f"Setting: match threshold = {value}")
            elif key == "min_speech_s":
                if hasattr(state, '_streaming'):
                    state._streaming.min_speech_s = float(value)
                    state._streaming.min_speech_samples = int(float(value) * CFG["sample_rate"])
                log.info(f"Setting: min speech = {value}s")
            elif key == "energy_threshold":
                # Update CFG too — VADProcessor._extract_energy reads from CFG,
                # so this slider now controls BOTH the local-mic and remote-mic
                # paths (previously only the local one was affected).
                CFG["energy_threshold"] = float(value)
                if hasattr(state, '_streaming'):
                    state._streaming.energy_threshold = float(value)
                log.info(f"Setting: energy threshold = {value} (CFG + streaming)")
            elif key == "fade_delay":
                # Persist under the canonical config.json key name (fade_delay_s)
                # so it survives restart, and broadcast to display clients live.
                CFG["fade_delay_s"] = float(value)
                try:
                    loop = state._loop
                    if loop and loop.is_running():
                        asyncio.run_coroutine_threadsafe(
                            broadcast({"type": "setting", "key": "fade_delay", "value": float(value)}), loop)
                except:
                    pass
                log.info(f"Setting: fade delay = {value}s")
            elif key == "fade_duration":
                CFG["fade_duration_s"] = float(value)
                try:
                    loop = state._loop
                    if loop and loop.is_running():
                        asyncio.run_coroutine_threadsafe(
                            broadcast({"type": "setting", "key": "fade_duration", "value": float(value)}), loop)
                except:
                    pass
                log.info(f"Setting: fade duration = {value}s")
            elif key == "min_display":
                # v5.6 stack mode: minimum time a line must stay visible before
                # it can be replaced. 0 disables the gate (legacy behavior).
                CFG["min_display_s"] = float(value)
                try:
                    loop = state._loop
                    if loop and loop.is_running():
                        asyncio.run_coroutine_threadsafe(
                            broadcast({"type": "setting", "key": "min_display", "value": float(value)}), loop)
                except:
                    pass
                log.info(f"Setting: min display = {value}s")
            elif key == "context_lines":
                # v5.6 stack mode: number of previous lines to show stacked
                # above the current one. 0 = legacy single-line; 1 or 2 =
                # stack mode with that many context lines.
                CFG["context_lines_count"] = int(float(value))  # slider gives float
                try:
                    loop = state._loop
                    if loop and loop.is_running():
                        asyncio.run_coroutine_threadsafe(
                            broadcast({"type": "setting", "key": "context_lines", "value": int(float(value))}), loop)
                except:
                    pass
                log.info(f"Setting: context lines = {int(float(value))}")
            elif key == "font_scale":
                CFG["font_scale"] = float(value)
                try:
                    loop = state._loop
                    if loop and loop.is_running():
                        asyncio.run_coroutine_threadsafe(
                            broadcast({"type": "setting", "key": "font_scale", "value": float(value)}), loop)
                except:
                    pass
                log.info(f"Setting: font scale = {value}x")
            elif key == "text_x":
                CFG["text_x"] = float(value)
                try:
                    loop = state._loop
                    if loop and loop.is_running():
                        asyncio.run_coroutine_threadsafe(
                            broadcast({"type": "setting", "key": "text_x", "value": float(value)}), loop)
                except:
                    pass
                log.info(f"Setting: text_x = {value}vw")
            elif key == "text_y":
                CFG["text_y"] = float(value)
                try:
                    loop = state._loop
                    if loop and loop.is_running():
                        asyncio.run_coroutine_threadsafe(
                            broadcast({"type": "setting", "key": "text_y", "value": float(value)}), loop)
                except:
                    pass
                log.info(f"Setting: text_y = {value}vh")
            elif key == "text_width":
                CFG["text_width"] = float(value)
                try:
                    loop = state._loop
                    if loop and loop.is_running():
                        asyncio.run_coroutine_threadsafe(
                            broadcast({"type": "setting", "key": "text_width", "value": float(value)}), loop)
                except:
                    pass
                log.info(f"Setting: text_width = {value}vw")
            elif key == "sliding_window_enabled":
                # Toggle sliding-window ASR mode. Immediate effect — no restart
                # needed. When ON, silence-trigger is bypassed and we emit a
                # chunk every `sliding_hop_s` seconds covering the last
                # `sliding_window_s` seconds of audio. Higher CPU, lower latency
                # on continuous monologue.
                val = bool(value) if not isinstance(value, str) else (value.lower() in ("1","true","on","yes"))
                CFG["sliding_window_enabled"] = val
                if hasattr(state, '_streaming') and state._streaming:
                    state._streaming.sliding_window_enabled = val
                try:
                    loop = state._loop
                    if loop and loop.is_running():
                        asyncio.run_coroutine_threadsafe(
                            broadcast({"type": "setting", "key": "sliding_window_enabled", "value": val}), loop)
                except:
                    pass
                log.info(f"Setting: sliding_window_enabled = {val}")
            elif key == "sliding_window_s":
                v = float(value)
                CFG["sliding_window_s"] = v
                if hasattr(state, '_streaming') and state._streaming:
                    state._streaming.sliding_window_s = v
                try:
                    loop = state._loop
                    if loop and loop.is_running():
                        asyncio.run_coroutine_threadsafe(
                            broadcast({"type": "setting", "key": "sliding_window_s", "value": v}), loop)
                except:
                    pass
                log.info(f"Setting: sliding_window_s = {v}s")
            elif key == "sliding_hop_s":
                v = float(value)
                CFG["sliding_hop_s"] = v
                if hasattr(state, '_streaming') and state._streaming:
                    state._streaming.sliding_hop_s = v
                try:
                    loop = state._loop
                    if loop and loop.is_running():
                        asyncio.run_coroutine_threadsafe(
                            broadcast({"type": "setting", "key": "sliding_hop_s", "value": v}), loop)
                except:
                    pass
                log.info(f"Setting: sliding_hop_s = {v}s")
            elif key == "tier2_enabled":
                # Operator toggle for the semantic matcher. Flips a runtime flag
                # inside embeddings.py — model stays loaded so re-enabling is
                # instant. When False, is_enabled() returns False and the
                # Tier 2 branch in ParallelPipeline._process is skipped.
                val = bool(value) if not isinstance(value, str) else (value.lower() in ("1","true","on","yes"))
                CFG["tier2_enabled"] = val
                if HAS_TIER2 and emb_tier2 is not None:
                    try:
                        emb_tier2.set_enabled(val)
                    except Exception as e:
                        log.warning(f"tier2 set_enabled failed: {e}")
                try:
                    loop = state._loop
                    if loop and loop.is_running():
                        tier2_available = bool(HAS_TIER2 and emb_tier2 is not None and emb_tier2.is_available())
                        tier2_active = bool(tier2_available and emb_tier2.is_enabled())
                        asyncio.run_coroutine_threadsafe(
                            broadcast({"type": "setting", "key": "tier2_enabled", "value": val,
                                       "tier2_available": tier2_available, "tier2_active": tier2_active}), loop)
                except:
                    pass
                log.info(f"Setting: tier2_enabled = {val}")
            elif key == "tier2_threshold":
                # Semantic-similarity cutoff. Valid range 0.0–1.0, but we
                # keep it in the panel-sensible 0.60–0.90 band.
                try:
                    v = float(value)
                except (TypeError, ValueError):
                    log.warning(f"tier2_threshold: bad value {value!r}")
                    return
                if not (0.0 <= v <= 1.0):
                    log.warning(f"tier2_threshold: out of range {v}")
                    return
                CFG["tier2_threshold"] = v
                if HAS_TIER2 and emb_tier2 is not None:
                    try:
                        emb_tier2.configure(threshold=v)
                    except Exception as e:
                        log.warning(f"tier2 configure failed: {e}")
                try:
                    loop = state._loop
                    if loop and loop.is_running():
                        asyncio.run_coroutine_threadsafe(
                            broadcast({"type": "setting", "key": "tier2_threshold", "value": v}), loop)
                except:
                    pass
                log.info(f"Setting: tier2_threshold = {v}")
            elif key == "match_window_forward":
                # Step 1 (2026-05-05): operator-tunable forward search window for
                # find_match. Wider = more chance to catch the actor when they've
                # moved ahead, but more risk of locking onto a far-off similar
                # phrase (proper-noun-rich scenes). Default 15.
                try:
                    v = int(value)
                except (TypeError, ValueError):
                    log.warning(f"match_window_forward: bad value {value!r}")
                    return
                if not (3 <= v <= 100):
                    log.warning(f"match_window_forward: out of range {v}")
                    return
                CFG["match_window_forward"] = v
                try:
                    loop = state._loop
                    if loop and loop.is_running():
                        asyncio.run_coroutine_threadsafe(
                            broadcast({"type": "setting", "key": "match_window_forward", "value": v}), loop)
                except:
                    pass
                log.info(f"Setting: match_window_forward = {v}")
            elif key == "match_window_backward":
                # Step 1 (2026-05-05): operator-tunable backward search window.
                # Backward window catches "actor repeats line" or "matcher
                # already advanced too eagerly". Default 3 — increasing helps
                # catch echo repeats, but at the cost of more false re-matches
                # on early segments.
                try:
                    v = int(value)
                except (TypeError, ValueError):
                    log.warning(f"match_window_backward: bad value {value!r}")
                    return
                if not (0 <= v <= 30):
                    log.warning(f"match_window_backward: out of range {v}")
                    return
                CFG["match_window_backward"] = v
                try:
                    loop = state._loop
                    if loop and loop.is_running():
                        asyncio.run_coroutine_threadsafe(
                            broadcast({"type": "setting", "key": "match_window_backward", "value": v}), loop)
                except:
                    pass
                log.info(f"Setting: match_window_backward = {v}")
            elif key == "tier2_max_skip":
                # Step 1 (2026-05-05): operator-tunable cap on Tier 2 forward
                # leap distance. Default 6 — Tier 2 is conservative because
                # MiniLM at long range can pick spurious matches. Operator may
                # raise to 15-25 if a multi-voice scene has put the matcher far
                # behind and Tier 2 keeps logging "skip > MAX_SKIP rejected".
                try:
                    v = int(value)
                except (TypeError, ValueError):
                    log.warning(f"tier2_max_skip: bad value {value!r}")
                    return
                if not (1 <= v <= 50):
                    log.warning(f"tier2_max_skip: out of range {v}")
                    return
                CFG["tier2_max_skip"] = v
                if HAS_TIER2 and emb_tier2 is not None:
                    try:
                        emb_tier2.configure(max_skip=v)
                    except Exception as e:
                        log.warning(f"tier2 configure(max_skip) failed: {e}")
                try:
                    loop = state._loop
                    if loop and loop.is_running():
                        asyncio.run_coroutine_threadsafe(
                            broadcast({"type": "setting", "key": "tier2_max_skip", "value": v}), loop)
                except:
                    pass
                log.info(f"Setting: tier2_max_skip = {v}")
            elif key == "tier2_min_no_match_streak":
                # Step 1 (2026-05-05): operator-tunable threshold for when Tier 2
                # activates. Default 3 NO_MATCH in a row before Tier 2 kicks in.
                # Lowering (e.g., 2) makes Tier 2 more aggressive at the cost of
                # spurious semantic matches; raising (e.g., 5) reserves it for
                # genuinely stuck situations.
                try:
                    v = int(value)
                except (TypeError, ValueError):
                    log.warning(f"tier2_min_no_match_streak: bad value {value!r}")
                    return
                if not (1 <= v <= 20):
                    log.warning(f"tier2_min_no_match_streak: out of range {v}")
                    return
                CFG["tier2_min_no_match_streak"] = v
                if HAS_TIER2 and emb_tier2 is not None:
                    try:
                        emb_tier2.configure(min_no_match_streak=v)
                    except Exception as e:
                        log.warning(f"tier2 configure(min_no_match_streak) failed: {e}")
                try:
                    loop = state._loop
                    if loop and loop.is_running():
                        asyncio.run_coroutine_threadsafe(
                            broadcast({"type": "setting", "key": "tier2_min_no_match_streak", "value": v}), loop)
                except:
                    pass
                log.info(f"Setting: tier2_min_no_match_streak = {v}")
            elif key in ("font_family", "font_weight", "font_italic",
                         "anim_typewriter", "anim_speed_ms"):
                # Categorical / display-only settings — value is string/bool/number,
                # passed through verbatim. server.py never reads these; display.html does.
                CFG[key] = value
                try:
                    loop = state._loop
                    if loop and loop.is_running():
                        asyncio.run_coroutine_threadsafe(
                            broadcast({"type": "setting", "key": key, "value": value}), loop)
                except:
                    pass
                log.info(f"Setting: {key} = {value}")

            # Persist to config.json on disk so the operator's tuned defaults
            # survive a server restart. Only writes keys we explicitly allow.
            if key in PERSISTED_KEYS or key in ("fade_delay", "fade_duration", "min_display", "context_lines"):
                save_config()

            # T3 (2026-05-05): cockpit telemetry — record the change.
            # No-op if old == new (e.g. operator tapped the slider but it
            # snapped back to the same value).
            try:
                record_settings_change(state, ts=time.monotonic(),
                                        key=key, old=_old_for_telem, new=value)
            except Exception as _t3err:
                log.debug(f"settings_change telem error (suppressed): {_t3err}")

async def broadcast(data: dict):
    if not state.websocket_clients:
        return
    dead = set()
    for ws in state.websocket_clients:
        try:
            await ws.send_json(data)
        except:
            dead.add(ws)
    state.websocket_clients -= dead

def broadcast_subtitle(en: str, fr: str, mode: str, confidence: float,
                       hold_duration_seconds: Optional[float] = None,
                       seg_id: Optional[int] = None,
                       skip_count: int = 0):
    state.current_subtitle = en
    state.current_fr = fr
    state.mode = mode
    state.confidence = confidence

    # Empty en = "clear display" signal — do NOT record as history and do NOT
    # attach context. The display handles this as a fade-out trigger.
    is_clear_signal = not (en and en.strip())

    # If this IS a clear signal, the client screen is about to empty out —
    # reset what's visible so subsequent Case B can't re-show pre-clear
    # entries as context.
    if is_clear_signal:
        state._visible_on_client = set()

    # Compute payload `position` from seg_id when provided so the operator's
    # highlight convention stays consistent across MATCH, GOTO, advance,
    # retreat events. Operator DOM has items[0] = startRow, items[k+1] =
    # segments[k]. To highlight the displayed seg, we need position = seg_id + 1.
    # Falling back to state.current_pos preserves legacy behavior for the
    # empty/clear broadcast (no seg_id) and edge cases.
    if seg_id is not None:
        payload_position = seg_id + 1
    else:
        payload_position = state.current_pos

    data = {
        "type": "subtitle", "en": en, "fr": fr, "mode": mode,
        "confidence": confidence,
        "scene": CFG["scenes"][state.current_scene]["name"] if state.current_scene < len(CFG["scenes"]) else "",
        "position": payload_position, "total": len(state.segments),
    }

    # v5.6 stack mode — context sourcing logic (Joris 2026-04-22 evening):
    #
    # There are TWO distinct reasons to show context:
    # (A) REAL SKIP — matcher jumped forward >=2 segs. Audience missed the
    #     in-between lines; show the closest skipped ones so they catch up.
    #     Source: state.segments[seg_id - n_context .. seg_id - 1].
    # (B) FAST LINEAR — skip 0 or 1 but the previous line just arrived less
    #     than min_display_s ago. The audience may not have had time to read
    #     it; stack it above the current so it lingers visually. Source: the
    #     last actually-broadcast line (state._recent_broadcasts[-1]).
    #
    # Rules that apply to both:
    # - context_lines_count > 0 to enable stacking at all
    # - Freshness gate: if last broadcast is older than fade_delay + fade_dur
    #   + 2s buffer, audience has visually lost it — no context (audience
    #   just saw blank). Avoids "ghost resurrection".
    if not is_clear_signal and seg_id is not None:
        n_context = int(CFG.get("context_lines_count", 0))
        if n_context > 0:
            ctx_lines = []
            now_ts = time.monotonic()

            if skip_count >= 1:
                # Case A — actor skipped at least one seg: show the closest
                # N skipped segs from the script (state.segments). Script
                # text is never stale, so no freshness or history guard is
                # needed. skip_count is literally the number of skipped
                # segs: skip=1 → 1 skipped, skip=2 → 2, etc.
                # (Originally was `>= 2`; revised to `>= 1` 2026-04-23 after
                # Joris test — skip=1 DOES mean a seg was skipped and the
                # audience should see it in context.)
                n_take = min(n_context, skip_count)
                start_id = max(0, seg_id - n_take)
                ctx_lines = [
                    state.segments[cid].en
                    for cid in range(start_id, seg_id)
                    if 0 <= cid < len(state.segments)
                ]
            elif state._recent_broadcasts:
                # Case B — exact advance (skip 0) but the JUST-previous line
                # arrived recently. Show up to N of the most recent broadcasts
                # that are STILL VISUALLY PRESENT on the audience's screen.
                #
                # TWO gates apply together:
                # 1. Per-entry time freshness: entry must be younger than
                #    fade_delay_s + fade_duration_s (fully visible or still fading).
                # 2. Still-on-client filter: entry's `en` must be in
                #    state._visible_on_client, which tracks exactly what the
                #    LAST broadcast put on the audience's screen (current +
                #    context). If a preceding broadcast went solo (empty
                #    context), older entries dropped off the screen and are
                #    NOT in _visible_on_client — so they can't ghost-back.
                #
                # Fix for Joris 2026-04-23 bug:
                #   seg 36 (skip=1, context=[35]) → 37 (skip=0, gap too big, solo)
                #   → 38 (skip=0, gap too big, solo) → 39 (fast, Case B fires)
                # Case B history filter said 37 and 38 were fresh → context=[37, 38].
                # But 37 had DROPPED OFF at 38's solo broadcast (38 arrived with
                # no context, so display cleared 37). _visible_on_client now
                # captures that: after 38 solo, set = {38 only}, so 37 can't
                # be reintroduced at 39's broadcast.
                last_entry = state._recent_broadcasts[-1]
                time_since_last = now_ts - last_entry["ts"]
                per_entry_cutoff_s = (
                    float(CFG.get("fade_delay_s", 4.0))
                    + float(CFG.get("fade_duration_s", 1.2))
                )
                min_display_s = float(CFG.get("min_display_s", 0.0))
                if (min_display_s > 0
                        and time_since_last < min_display_s):
                    recent_fresh = [
                        b for b in state._recent_broadcasts[-n_context:]
                        if b.get("en")
                        and (now_ts - b["ts"]) < per_entry_cutoff_s
                        and b["en"] in state._visible_on_client
                    ]
                    ctx_lines = [b["en"] for b in recent_fresh]

            if ctx_lines:
                data["context"] = ctx_lines

    # Optional per-seg hold override (e.g., epitaph/final-line). Display.html
    # uses this value instead of its global fadeDelay when present.
    if hold_duration_seconds is not None:
        data["hold_duration_seconds"] = float(hold_duration_seconds)

    # Pass min_display_s in the payload so display.html has it at handshake
    # time without a separate config fetch. Display uses this as a MIN gate:
    # a newer line cannot replace the current one before min_display_s
    # elapsed, queuing it instead.
    data["min_display_s"] = float(CFG.get("min_display_s", 0.0))

    # Append to history AFTER context is computed (so "current" isn't in its
    # own context). Cap at 5 recent entries to bound memory + the max
    # practical stack depth on display.
    if not is_clear_signal:
        state._recent_broadcasts.append({
            "en": en, "ts": time.monotonic(), "seg_id": seg_id,
        })
        if len(state._recent_broadcasts) > 5:
            state._recent_broadcasts = state._recent_broadcasts[-5:]

        # Update what's currently on the audience's screen = {current} ∪ context.
        # Case B uses this on the NEXT broadcast to avoid resurrecting entries
        # that dropped off the screen in the meantime (e.g. solo broadcast
        # between two fast ones).
        ctx_set = set(data.get("context", []) or [])
        state._visible_on_client = ctx_set | {en}

    try:
        loop = state._loop
        if loop and loop.is_running():
            asyncio.run_coroutine_threadsafe(broadcast(data), loop)
    except Exception as e:
        log.warning(f"Broadcast failed: {e}")

# ── aiohttp web app ──────────────────────────────────────────────
async def _config_json_handler(_request):
    """Serve /config.json with no-store so browsers don't cache stale defaults.

    Bug: the previous default aiohttp static handler served config.json
    without Cache-Control, so after a server restart Chrome/Edge kept
    delivering the OLD cached JSON to operator.html and display.html. The
    operator slider appeared to 'reset' to whatever value was in the
    cached copy — even though the live server had the correct persisted
    value. Fix: force fresh fetches by marking the response no-store.
    See 2026-04-20 rehearsal — `fade_delay_s=5.0` appeared as 4.0 after
    restart until Ctrl+F5.
    """
    cfg_path = BASE_DIR / "config.json"
    return web.FileResponse(
        cfg_path,
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


def _no_cache_html_handler_factory(filename: str):
    """Build a handler that serves an HTML/JS asset under BASE_DIR with
    no-cache headers. Same pattern as _config_json_handler — forces the
    browser to fetch a fresh copy on every reload, so cockpit/operator
    fixes don't get stuck behind a 304 cache hit.

    Joris (2026-05-06 ~01:09): pushed admin.html updates but browser
    served a cached version, leaving the new pause logic invisible.
    """
    async def _handler(_request):
        path = BASE_DIR / filename
        return web.FileResponse(
            path,
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate",
                "Pragma": "no-cache",
                "Expires": "0",
            },
        )
    return _handler

# ── Cockpit REST API (T5, 2026-05-05) ────────────────────────────
# Endpoints for the /admin.html cockpit:
#   GET  /api/sessions           list current + past sessions
#   GET  /api/sessions/current   return live in-memory telemetry as JSON
#   GET  /api/sessions/<id>      load past session from disk
#   GET  /api/thresholds         current configured threshold values
#   POST /api/goto-expected      jump current_pos to expected_seg
# All cockpit endpoints are localhost-Tailscale-only (no auth) — same
# trust boundary as the operator panel.


async def _api_sessions_handler(request):
    """List sessions: current + available on-disk."""
    try:
        sessions_dir = BASE_DIR / "sessions"
        available = list_session_files(sessions_dir)
        current = getattr(state, "_cockpit_session_id", None)
        return web.json_response({
            "current": current,
            "available": available,
        })
    except Exception as e:
        log.warning(f"/api/sessions error: {e}")
        return web.json_response({"error": str(e)}, status=500)


async def _api_session_current_handler(request):
    """Return the live in-memory session as JSON."""
    try:
        sid = getattr(state, "_cockpit_session_id", None)
        started = getattr(state, "_cockpit_session_started_iso", None)
        if sid is None:
            return web.json_response(
                {"error": "cockpit session not initialized"}, status=503,
            )
        payload = serialize_session(state, sid, started or "",
                                      __version__, dict(CFG))
        return web.json_response(payload)
    except Exception as e:
        log.warning(f"/api/sessions/current error: {e}")
        return web.json_response({"error": str(e)}, status=500)


async def _api_session_by_id_handler(request):
    """Load a past session by ID."""
    try:
        sid = request.match_info["session_id"]
        # Defensive: only accept session-ID-pattern strings; reject any
        # path traversal attempt
        if "/" in sid or "\\" in sid or ".." in sid:
            return web.json_response({"error": "invalid id"}, status=400)
        path = BASE_DIR / "sessions" / f"{sid}.json"
        data = load_session(path)
        if data is None:
            return web.json_response({"error": "not found"}, status=404)
        return web.json_response(data)
    except Exception as e:
        log.warning(f"/api/sessions/<id> error: {e}")
        return web.json_response({"error": str(e)}, status=500)


async def _api_pace_table_handler(request):
    """Return the loaded empirical pace table for cockpit chart overlays.
    Used by the script ribbon to lay out segments by empirical-time
    width and by the live-pace chart to render the historical reference
    line. If no pace table is loaded, returns 404."""
    try:
        table = getattr(state, "_pace_table", None)
        if not table:
            return web.json_response({"error": "no pace_table loaded"},
                                       status=404)
        # Serialize int-keyed dict as str-keyed for JSON compat
        return web.json_response({
            "n_segments": len(table),
            "pace_table": {str(k): v for k, v in table.items()},
        })
    except Exception as e:
        log.warning(f"/api/pace-table error: {e}")
        return web.json_response({"error": str(e)}, status=500)


async def _api_thresholds_handler(request):
    """Return the current configured threshold values for chart overlays."""
    try:
        out = {
            "match_threshold": float(CFG.get("match_threshold", 0.5)),
            "tier2_threshold": float(CFG.get("tier2_threshold", 0.72)),
            # 2026-05-11 Step 3 reform: tier2_max_skip default bumped 6→15.
            "tier2_max_skip": int(CFG.get("tier2_max_skip", 15)),
            "tier2_min_no_match_streak": int(CFG.get("tier2_min_no_match_streak", 3)),
            "match_window_forward": int(CFG.get("match_window_forward", 15)),
            "match_window_backward": int(CFG.get("match_window_backward", 3)),
            "energy_threshold": float(CFG.get("energy_threshold", 0.003)),
            "EMERGENCY_THRESHOLD": EMERGENCY_THRESHOLD,
            "EMERGENCY_MIN_CONF": EMERGENCY_MIN_CONF,
            "EMERGENCY_MATCH_THRESHOLD": EMERGENCY_MATCH_THRESHOLD,
            "EMERGENCY_RANGE_HALFWIDTH": EMERGENCY_RANGE_HALFWIDTH,
        }
        return web.json_response(out)
    except Exception as e:
        log.warning(f"/api/thresholds error: {e}")
        return web.json_response({"error": str(e)}, status=500)


async def _api_marks_handler(request):
    """POST: drop a named mark at the current time. Body: {"ts": float?,
    "label": str}. ts defaults to time.monotonic() if omitted (server
    timeline). Returns {"ok": true, "mark": {...}}."""
    try:
        body = await request.json()
        label = body.get("label", "")
        ts = body.get("ts")
        if ts is None:
            ts = time.monotonic()
        record_mark(state, ts=float(ts), label=str(label))
        return web.json_response({
            "ok": True,
            "mark": {"ts": float(ts), "label": str(label)[:100]},
        })
    except Exception as e:
        log.warning(f"/api/marks error: {e}")
        return web.json_response({"error": str(e)}, status=500)


async def _api_goto_expected_handler(request):
    """POST: jump current_pos to expected_seg (the cockpit's GOTO Expected
    button). Body: {"target_seg": int}. Returns {"ok": true, "goto": int}
    on success; otherwise a 400.
    """
    try:
        body = await request.json()
        target = body.get("target_seg")
        if not isinstance(target, int):
            return web.json_response(
                {"error": "target_seg must be an int"}, status=400,
            )
        if not state.segments:
            return web.json_response(
                {"error": "no script loaded"}, status=503,
            )
        if not (0 <= target < len(state.segments)):
            return web.json_response(
                {"error": f"target_seg out of range [0, {len(state.segments)})"},
                status=400,
            )
        # Reuse the existing operator goto handler so all the same
        # invariants apply (mark spoken, broadcast subtitle, after_goto
        # countdown, _pace_history clear, etc.)
        handle_operator_command({"action": "goto", "index": target})
        return web.json_response({"ok": True, "goto": target,
                                    "current_pos": state.current_pos})
    except Exception as e:
        log.warning(f"/api/goto-expected error: {e}")
        return web.json_response({"error": str(e)}, status=500)


# ── Script Editor v1 — Phase 1 (text edits) ──────────────────────
# SCRIPT_EDITOR_V1_SPEC.md. Operator opens /script-edit, edits FR/EN
# per segment, saves via POST /api/script/edit. Phase 1 is text-only
# (no segment count change), so the matcher's in-memory state stays
# consistent: we mutate state.segments[idx].fr / .en in place AND
# rewrite script.json on disk. Backups are kept under
# BASE_DIR/script-backups/script.bak-{ts}.json (5 newest retained).
#
# Concurrency: a single asyncio.Lock (state._script_edit_lock) is
# acquired per save so concurrent operators can't interleave writes.
# The lock is created lazily on first save (so AppState() default
# construction doesn't bind it to an off-loop event loop).

# Phase 1 limits — keep these in module scope so tests can monkey-patch.
SCRIPT_EDIT_MAX_TEXT_LEN = 5000
SCRIPT_EDIT_BACKUP_KEEP = 5


def _script_edit_backup_dir():
    """Backup directory path. Created on first save."""
    return BASE_DIR / "script-backups"


def _script_edit_script_path():
    """Path to the live script.json. Indirection so tests can override."""
    return BASE_DIR / "script.json"


def _script_edit_rotate_backups(backup_dir, keep=SCRIPT_EDIT_BACKUP_KEEP):
    """Keep only the `keep` newest script.bak-*.json files in backup_dir.
    Pure helper — also covered by a dedicated test."""
    try:
        backups = sorted(
            backup_dir.glob("script.bak-*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for old in backups[keep:]:
            try:
                old.unlink()
            except OSError:
                pass
    except Exception as e:
        log.warning(f"script-edit: backup rotation failed: {e}")


async def _api_script_edit_handler(request):
    """POST /api/script/edit — apply a batch of text edits.

    Body: {"edits": [{"seg_idx": int, "fr": str, "en": str}, ...]}
    Returns 200 {"saved": N, "backup": "script.bak-...", "warnings": []}
    or 400 on validation failure / 500 on I/O error.

    Behavior (per SCRIPT_EDITOR_V1_SPEC.md "Backend: edits API"):
      1. Validate ALL edits before mutating any (atomic).
      2. Acquire write lock (asyncio.Lock).
      3. Backup current script.json verbatim.
      4. Rotate: keep 5 newest backups.
      5. Read script.json, apply edits to segments array, append a
         changelog entry (if `changelog` key exists or absent: created).
      6. Atomic write (.tmp → rename).
      7. Mutate in-memory state.segments[idx].fr / .en.
      8. WS broadcast {"type": "script_updated", "edits": [...]}.
      9. Return 200.
    """
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"error": "invalid JSON body"}, status=400)
    if not isinstance(body, dict):
        return web.json_response({"error": "body must be an object"}, status=400)
    edits = body.get("edits")
    if not isinstance(edits, list) or not edits:
        return web.json_response(
            {"error": "edits must be a non-empty list"}, status=400,
        )

    # ── Validate all edits up-front (atomic semantics) ──────────────
    n_segs = len(state.segments)
    if n_segs == 0:
        return web.json_response({"error": "no script loaded"}, status=503)

    seen_idx = set()
    for i, ed in enumerate(edits):
        if not isinstance(ed, dict):
            return web.json_response(
                {"error": f"edit[{i}] must be an object"}, status=400,
            )
        seg_idx = ed.get("seg_idx")
        fr = ed.get("fr")
        en = ed.get("en")
        if not isinstance(seg_idx, int):
            return web.json_response(
                {"error": f"edit[{i}].seg_idx must be int"}, status=400,
            )
        # 2026-05-11: only check seg_idx >= 0 upfront. The upper-bound
        # check happens inside the lock against DISK state (line ~5685),
        # because the operator may have done a structural edit in this
        # session that grew script.json beyond the in-memory count.
        # In-memory state is never mutated until restart, so its count
        # lags behind. See _structural_validate_seg_idx docstring for
        # the full rule.
        if seg_idx < 0:
            return web.json_response(
                {"error": f"edit[{i}].seg_idx={seg_idx} must be >= 0"},
                status=400,
            )
        if seg_idx in seen_idx:
            return web.json_response(
                {"error": f"edit[{i}].seg_idx={seg_idx} duplicated"},
                status=400,
            )
        seen_idx.add(seg_idx)
        if not isinstance(fr, str) or not isinstance(en, str):
            return web.json_response(
                {"error": f"edit[{i}].fr and .en must be strings"},
                status=400,
            )
        if not fr.strip() or not en.strip():
            return web.json_response(
                {"error": f"edit[{i}].fr and .en must be non-empty"},
                status=400,
            )
        if len(fr) >= SCRIPT_EDIT_MAX_TEXT_LEN or \
                len(en) >= SCRIPT_EDIT_MAX_TEXT_LEN:
            return web.json_response(
                {"error": f"edit[{i}] text exceeds "
                          f"{SCRIPT_EDIT_MAX_TEXT_LEN} chars"},
                status=400,
            )

    # ── Lazy-init the lock on the running event loop ────────────────
    lock = getattr(state, "_script_edit_lock", None)
    if lock is None:
        lock = asyncio.Lock()
        state._script_edit_lock = lock

    async with lock:
        script_path = _script_edit_script_path()
        backup_dir = _script_edit_backup_dir()
        try:
            backup_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            log.warning(f"script-edit: cannot create backup dir: {e}")
            return web.json_response(
                {"error": f"cannot create backup dir: {e}"}, status=500,
            )

        # 1) Backup current script.json verbatim BEFORE any change.
        ts = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        backup_name = f"script.bak-{ts}.json"
        backup_path = backup_dir / backup_name
        try:
            if script_path.exists():
                shutil.copy2(str(script_path), str(backup_path))
            else:
                # No live script.json — write an empty marker so the
                # response still references a backup file (uncommon
                # path; mostly hit by tests that supply a fresh dir).
                backup_path.write_text("{}", encoding="utf-8")
        except OSError as e:
            log.warning(f"script-edit: backup copy failed: {e}")
            return web.json_response(
                {"error": f"backup failed: {e}"}, status=500,
            )

        # 2) Rotate: keep 5 newest.
        _script_edit_rotate_backups(backup_dir, keep=SCRIPT_EDIT_BACKUP_KEEP)

        # 3) Read current script.json (preserve all top-level keys).
        try:
            if script_path.exists():
                with open(script_path, encoding="utf-8") as f:
                    script_data = json.load(f)
            else:
                # Reconstruct from in-memory segments if the live file
                # is absent. Should never happen at runtime; defensive.
                script_data = {
                    "segments": [
                        {"id": s.id, "fr": s.fr, "en": s.en}
                        for s in state.segments
                    ],
                }
        except Exception as e:
            log.warning(f"script-edit: read script.json failed: {e}")
            return web.json_response(
                {"error": f"read script failed: {e}"}, status=500,
            )

        segs = script_data.get("segments")
        if not isinstance(segs, list):
            return web.json_response(
                {"error": "script.json missing segments array"}, status=500,
            )

        # 4) Apply edits to the on-disk dict's segments array.
        # We trust seg_idx == positional index (matches load_script and
        # the rest of the matcher). The per-seg `id` field is preserved
        # by mutating in place rather than rebuilding the row.
        for ed in edits:
            seg_idx = ed["seg_idx"]
            if not (0 <= seg_idx < len(segs)):
                return web.json_response(
                    {"error": f"seg_idx={seg_idx} out of range "
                              f"[0, {len(segs)}) on disk"},
                    status=400,
                )
            segs[seg_idx]["fr"] = ed["fr"]
            segs[seg_idx]["en"] = ed["en"]

        # 5) Append a changelog entry (best-effort; preserves existing
        # changelog format which is a list of {version,date,changes,...}
        # in the live script).
        try:
            cl = script_data.get("changelog")
            if not isinstance(cl, list):
                cl = []
                script_data["changelog"] = cl
            cl.append({
                "date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "type": "edit",
                "seg_idx": [int(ed["seg_idx"]) for ed in edits],
                "by": "operator-ui",
            })
        except Exception as e:
            # Non-fatal; saving still proceeds.
            log.warning(f"script-edit: changelog append failed: {e}")

        # 6) Atomic write (.tmp → rename).
        tmp_path = script_path.with_suffix(script_path.suffix + ".tmp")
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(script_data, f, ensure_ascii=False, indent=2)
            os.replace(str(tmp_path), str(script_path))
        except OSError as e:
            log.warning(f"script-edit: atomic write failed: {e}")
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            return web.json_response(
                {"error": f"write failed: {e}"}, status=500,
            )

        # 7) Mutate in-memory state.segments WHERE POSSIBLE. Phase 1
        # text edits keep array length constant — matcher state safe.
        # BUT: post-structural-edit, the on-disk script may have more
        # segments than the in-memory state.segments (in-memory is
        # intentionally not mutated by structural edits — restart
        # required to refresh). For those out-of-range edits, the disk
        # write is enough; in-memory will catch up on restart.
        edited_idx = []
        for ed in edits:
            seg_idx = ed["seg_idx"]
            if 0 <= seg_idx < len(state.segments):
                seg = state.segments[seg_idx]
                seg.fr = ed["fr"]
                seg.en = ed["en"]
                # Recompute the cached normalized fields that Segment's
                # __post_init__ derives from .fr (used by the matcher).
                try:
                    seg.fr_lower = seg.fr.lower().strip()
                    seg.fr_tokens = set(seg.fr_lower.split())
                except Exception:
                    pass
            # else: out-of-range relative to in-memory — disk-only edit,
            # in-memory will pick it up after the mandatory restart.
            edited_idx.append(seg_idx)

        # 8) Broadcast WS so other clients (cockpit-mini, display,
        # other operators) reload. NOT a 'subtitle' message — that
        # would reset display.html's fade timer.
        try:
            await broadcast({
                "type": "script_updated",
                "edits": edited_idx,
            })
        except Exception as e:
            log.warning(f"script-edit: WS broadcast failed: {e}")

        log.info(
            f"script-edit: saved {len(edits)} edits, backup={backup_name}"
        )
        return web.json_response({
            "saved": len(edits),
            "backup": backup_name,
            "warnings": [],
        })


# ── Script Editor v1 — Phase 2 (structural edits: split / merge) ─
# 2026-05-11. SCRIPT_EDITOR_V1_SPEC.md. Structural edits change the
# segment count, so the matcher's in-memory state would need a wide
# reindex (current_pos, _projection_anchor_seg, show_start_seg,
# _pace_history, embeddings cache, BGE token cache, rare-token index).
# Joris's locked decision: REQUIRE A SERVER RESTART after any structural
# edit. We:
#   1) write the new script.json atomically (.tmp → rename)
#   2) re-id rows positionally 0..N-1 (matches load_script's id==idx
#      assumption)
#   3) set state._restart_required = True (flag survives until reboot)
#   4) WS broadcast {type:"script_structural_change", ...,
#      restart_required: true} so all connected clients (script-edit
#      page, cockpit-mini, display, operator) can show the banner
#   5) DO NOT mutate state.segments / current_pos / pace_table /
#      embeddings cache. The operator restarts; on boot, load_script
#      rebuilds segments, _build_rare_token_index rebuilds, embeddings
#      auto-invalidate via _script_hash mismatch (embeddings.py), BGE
#      token cache auto-invalidates via validate_script_hash
#      (bge_rerank.py).
# All requests are pre-show only — the spec says this; nothing in this
# build enforces a runtime "in show" check beyond not touching live
# state. The hard show-lockout (was Phase 2 spec) was dropped in favor
# of restart-required + operator discipline (sub-agent task scope).


def _structural_validate_seg_idx(seg_idx, n_segs, require_next=False):
    """Return (ok, error_json, status) for a structural seg_idx.

    require_next=True forbids the last index (used by merge — must have
    a seg_idx+1 to combine).

    NOTE on n_segs source (2026-05-11 fix): callers should pass the
    DISK-SIDE segment count (read inside the lock), NOT len(state.segments).
    The in-memory state is intentionally never mutated until restart
    (the whole point of the restart-required design), so it lags behind
    every accepted structural edit. Validating against in-memory count
    rejects valid sequential edits like split→merge before restart.
    For an upfront "is this a sane int" check before reading disk, use
    n_segs=None which skips the range check.
    """
    if not isinstance(seg_idx, int):
        return False, {"error": "seg_idx must be int"}, 400
    if seg_idx < 0:
        return False, {"error": f"seg_idx={seg_idx} must be >= 0"}, 400
    # Upfront-only mode: skip the upper-bound check (caller validates
    # against disk inside the lock).
    if n_segs is None:
        return True, None, 200
    if n_segs == 0:
        return False, {"error": "no script loaded"}, 503
    upper = n_segs - 1 if require_next else n_segs
    if not (0 <= seg_idx < upper):
        bound = f"[0, {upper})"
        return False, {
            "error": f"seg_idx={seg_idx} out of range {bound}",
        }, 400
    return True, None, 200


async def _structural_prepare(seg_idx):
    """Shared boilerplate for split/merge handlers.

    Returns (lock, script_path, backup_dir, backup_name) ready for use.
    Caller is responsible for `async with lock:` and the actual mutation.
    Raises OSError on backup dir creation / copy failure (caller catches
    and returns 500).
    """
    lock = getattr(state, "_script_edit_lock", None)
    if lock is None:
        lock = asyncio.Lock()
        state._script_edit_lock = lock
    script_path = _script_edit_script_path()
    backup_dir = _script_edit_backup_dir()
    return lock, script_path, backup_dir


def _structural_write_and_flag(script_path, script_data):
    """Atomic write of `script_data` to script_path, then set the
    state._restart_required flag. Returns nothing; raises OSError on
    write failure (caller must catch + return 500)."""
    tmp_path = script_path.with_suffix(script_path.suffix + ".tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(script_data, f, ensure_ascii=False, indent=2)
        os.replace(str(tmp_path), str(script_path))
    except OSError:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    # Flag the running process: a restart is required for the new
    # script.json to take effect (state.segments / embeddings / BGE
    # token cache all bind to the on-disk file at boot).
    state._restart_required = True


# ── pace_table reindex on structural edits (2026-05-11) ─────────────
# When script.json gains or loses a segment, pace_table.json's
# positional keys go stale. We auto-shift the table so future shows
# don't get a degraded matcher. Both the on-disk file and the
# in-memory state._pace_table are updated in lockstep.
#
# The schema (built by tools/build_pace_table_from_wav.py) has THREE
# positional structures:
#   - pace_table:           dict[str_seg_idx -> float_seconds]
#   - alignment_confidence: dict[str_seg_idx -> float_score]
#   - skipped_seg_idx:      list[int]  (segs that weren't aligned)
# Plus a top-level n_segments scalar.
#
# Math:
#   SPLIT at N: every key k > N becomes k+1. The new key N+1 inherits
#               N's time (cheap approximation; the actor will say the
#               new line right after seg N's, so same time is a fair
#               anchor). alignment_confidence for N+1 = 0.0 (no audio
#               evidence — it's a freshly-inserted row).
#               skipped_seg_idx entries > N are bumped; new N+1 is
#               added to the skipped list (consistent with "no audio
#               alignment for this seg").
#   MERGE at N+(N+1): every key k > N+1 becomes k-1. Key N+1 is
#                    dropped. Key N keeps its existing time. Confidence
#                    for N is the max of N's and N+1's old confidences
#                    (the merged line is at least as well-anchored as
#                    its strongest component). skipped_seg_idx is
#                    rebuilt — removing N+1, shifting > N+1 down by 1.
def _pace_table_path():
    """Path to the live pace_table.json. Indirection so tests can
    override (mirrors _script_edit_script_path's pattern)."""
    return BASE_DIR / "pace_table.json"


def _shift_pace_table(data: dict, action: str, seg_idx: int) -> dict:
    """Pure transform: shift a pace_table.json payload to reflect a
    split or merge at `seg_idx`. Returns a NEW dict; does not mutate
    the input. action ∈ {"split", "merge"}.

    For split: array grew by one (a new empty seg sits at seg_idx+1).
    For merge: array shrank by one (seg_idx+1 was absorbed into seg_idx).
    """
    if action not in ("split", "merge"):
        raise ValueError(f"unknown action: {action!r}")

    pace_table = dict(data.get("pace_table") or {})
    alignment = dict(data.get("alignment_confidence") or {})
    skipped = list(data.get("skipped_seg_idx") or [])
    n_segments = int(data.get("n_segments") or 0)

    new_pace = {}
    new_align = {}
    new_skipped = []

    if action == "split":
        # All keys > seg_idx shift up by 1. New key seg_idx+1 gets
        # seg_idx's time as anchor (best low-cost approximation).
        anchor_time = float(pace_table.get(str(seg_idx), 0.0))
        for k_str, v in pace_table.items():
            k = int(k_str)
            new_k = k + 1 if k > seg_idx else k
            new_pace[str(new_k)] = float(v)
        # Insert the new row's time. Use seg_idx's time (the actor
        # delivers the new line immediately after seg_idx's content
        # — same audio time is a reasonable anchor with no other info).
        new_pace[str(seg_idx + 1)] = anchor_time
        for k_str, v in alignment.items():
            k = int(k_str)
            new_k = k + 1 if k > seg_idx else k
            new_align[str(new_k)] = float(v)
        # New row has no audio evidence → confidence 0.0.
        new_align[str(seg_idx + 1)] = 0.0
        # Shift skipped indices, then add the new row (it's by
        # definition "not aligned to audio" — it didn't exist when
        # the WAV was aligned).
        for k in skipped:
            new_skipped.append(k + 1 if k > seg_idx else k)
        new_skipped.append(seg_idx + 1)
        new_skipped.sort()
        new_n = n_segments + 1
    else:
        # MERGE at seg_idx (which absorbs seg_idx+1).
        # Drop key seg_idx+1; shift all keys > seg_idx+1 down by 1.
        # Confidence for seg_idx becomes max(N, N+1) — the merged
        # line is anchored at least as well as its better component.
        old_conf_a = float(alignment.get(str(seg_idx), 0.0))
        old_conf_b = float(alignment.get(str(seg_idx + 1), 0.0))
        for k_str, v in pace_table.items():
            k = int(k_str)
            if k == seg_idx + 1:
                continue  # dropped
            new_k = k - 1 if k > seg_idx + 1 else k
            new_pace[str(new_k)] = float(v)
        for k_str, v in alignment.items():
            k = int(k_str)
            if k == seg_idx + 1:
                continue
            new_k = k - 1 if k > seg_idx + 1 else k
            new_align[str(new_k)] = float(v)
        # Bump merged-into seg's confidence to the max of the two.
        if str(seg_idx) in new_align:
            new_align[str(seg_idx)] = max(old_conf_a, old_conf_b)
        for k in skipped:
            if k == seg_idx + 1:
                continue
            new_skipped.append(k - 1 if k > seg_idx + 1 else k)
        new_skipped.sort()
        new_n = max(0, n_segments - 1)

    out = dict(data)  # shallow copy preserves other metadata fields
    out["pace_table"] = new_pace
    out["alignment_confidence"] = new_align
    out["skipped_seg_idx"] = new_skipped
    out["n_segments"] = new_n
    # Note: schema_version, generated_at, method, source_wav, runtime
    # are all preserved as-is. The shift is a structural overlay; the
    # original WAV alignment remains the authoritative source.
    return out


def _reindex_pace_table_on_disk(action: str, seg_idx: int) -> bool:
    """Read pace_table.json, apply the shift, write back atomically,
    and refresh state._pace_table. Returns True on success, False if
    pace_table.json is missing or malformed (silent — pace_table is
    optional, the matcher tolerates a missing one via closest-anchor
    fallback). Logs WARNING on file errors.
    """
    p = _pace_table_path()
    if not p.exists():
        return False
    try:
        raw = p.read_text(encoding="utf-8")
        data = json.loads(raw) if raw.strip() else {}
    except (OSError, json.JSONDecodeError) as e:
        log.warning(f"pace_table reindex: read failed ({e}) — skipping")
        return False
    if not isinstance(data, dict) or "pace_table" not in data:
        log.warning("pace_table reindex: malformed file — skipping")
        return False
    try:
        new_data = _shift_pace_table(data, action, seg_idx)
    except ValueError as e:
        log.warning(f"pace_table reindex: shift failed ({e})")
        return False
    # Atomic write (mirror of _structural_write_and_flag).
    tmp_path = p.with_suffix(p.suffix + ".tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(new_data, f, ensure_ascii=False, indent=2)
        os.replace(str(tmp_path), str(p))
    except OSError as e:
        log.warning(f"pace_table reindex: write failed ({e})")
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        return False
    # Refresh the in-memory pace_table so the matcher uses the new
    # mapping immediately — no restart needed for this one (the
    # restart is needed for state.segments and embedding caches, but
    # the pace_table is just a dict).
    refreshed = _load_pace_table(p)
    if refreshed is not None:
        state._pace_table = refreshed
    log.info(
        f"pace_table reindexed for {action} at seg_idx={seg_idx}: "
        f"n_segments {data.get('n_segments')} -> {new_data['n_segments']}"
    )
    return True


async def _api_script_split_handler(request):
    """POST /api/script/split — insert an empty segment at seg_idx+1.

    Body: {"seg_idx": int} — 0 <= seg_idx < n_segs.
    Effect on script.json: a new row {"id": seg_idx+1, "fr": "", "en": ""}
    is inserted at position seg_idx+1; rows at >= seg_idx+1 shift up by
    one; ALL row ids are renumbered positionally 0..N-1.
    Effect on memory: state._restart_required = True; state.segments
    NOT mutated.
    Response: 200 {"action": "split", "seg_idx": int, "n_segs": int,
                   "backup": str, "restart_required": true}
              400 on out-of-range seg_idx.
              503 if no script loaded.
              500 on I/O failure.
    """
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"error": "invalid JSON body"}, status=400)
    if not isinstance(body, dict):
        return web.json_response({"error": "body must be an object"}, status=400)
    seg_idx = body.get("seg_idx")
    # Upfront sanity (is int, >= 0). Upper-bound check happens inside
    # the lock against disk state — see comment on
    # _structural_validate_seg_idx for why we don't use len(state.segments).
    ok, err, status = _structural_validate_seg_idx(
        seg_idx, n_segs=None, require_next=False,
    )
    if not ok:
        return web.json_response(err, status=status)

    lock, script_path, backup_dir = await _structural_prepare(seg_idx)
    async with lock:
        try:
            backup_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            log.warning(f"script-split: cannot create backup dir: {e}")
            return web.json_response(
                {"error": f"cannot create backup dir: {e}"}, status=500,
            )

        ts = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        backup_name = f"script.bak-{ts}.json"
        backup_path = backup_dir / backup_name
        try:
            if script_path.exists():
                shutil.copy2(str(script_path), str(backup_path))
            else:
                backup_path.write_text("{}", encoding="utf-8")
        except OSError as e:
            log.warning(f"script-split: backup copy failed: {e}")
            return web.json_response(
                {"error": f"backup failed: {e}"}, status=500,
            )
        _script_edit_rotate_backups(backup_dir, keep=SCRIPT_EDIT_BACKUP_KEEP)

        try:
            if script_path.exists():
                with open(script_path, encoding="utf-8") as f:
                    script_data = json.load(f)
            else:
                script_data = {
                    "segments": [
                        {"id": s.id, "fr": s.fr, "en": s.en}
                        for s in state.segments
                    ],
                }
        except Exception as e:
            log.warning(f"script-split: read script.json failed: {e}")
            return web.json_response(
                {"error": f"read script failed: {e}"}, status=500,
            )

        segs = script_data.get("segments")
        if not isinstance(segs, list):
            return web.json_response(
                {"error": "script.json missing segments array"}, status=500,
            )
        if not (0 <= seg_idx < len(segs)):
            return web.json_response(
                {"error": f"seg_idx={seg_idx} out of range "
                          f"[0, {len(segs)}) on disk"},
                status=400,
            )

        # ── The actual mutation ─────────────────────────────────────
        # Insert a new empty row at position seg_idx+1. Then re-id
        # positionally so id==idx (load_script's implicit assumption).
        segs.insert(seg_idx + 1, {"id": seg_idx + 1, "fr": "", "en": ""})
        for i, row in enumerate(segs):
            row["id"] = i
        script_data["segments"] = segs
        # segment_count is a top-level key in the live script — keep it
        # honest so any external reader sees the right count.
        script_data["segment_count"] = len(segs)

        # Append changelog entry (mirror existing edit-handler format).
        try:
            cl = script_data.get("changelog")
            if not isinstance(cl, list):
                cl = []
                script_data["changelog"] = cl
            cl.append({
                "date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "type": "split",
                "seg_idx": int(seg_idx),
                "new_seg_idx": int(seg_idx) + 1,
                "by": "operator-ui",
            })
        except Exception as e:
            log.warning(f"script-split: changelog append failed: {e}")

        try:
            _structural_write_and_flag(script_path, script_data)
        except OSError as e:
            log.warning(f"script-split: atomic write failed: {e}")
            return web.json_response(
                {"error": f"write failed: {e}"}, status=500,
            )

        # 2026-05-11: auto-reindex pace_table.json to match the new
        # script layout. Skips silently if no pace_table is present
        # (matcher tolerates that via closest-anchor fallback). Updates
        # the in-memory state._pace_table too so the matcher uses the
        # corrected mapping without waiting for the mandatory restart
        # (the restart is needed for state.segments / embeddings only).
        _reindex_pace_table_on_disk("split", int(seg_idx))

        try:
            await broadcast({
                "type": "script_structural_change",
                "action": "split",
                "seg_idx": int(seg_idx),
                "n_segs": len(segs),
                "restart_required": True,
            })
        except Exception as e:
            log.warning(f"script-split: WS broadcast failed: {e}")

        n_after = len(segs)
        n_before = n_after - 1
        log.info(
            f"script-split: inserted empty row after seg_idx={seg_idx}; "
            f"n_segs {n_before} -> {n_after}; restart_required=True; "
            f"backup={backup_name}"
        )
        return web.json_response({
            "action": "split",
            "seg_idx": int(seg_idx),
            "n_segs": n_after,
            "backup": backup_name,
            "restart_required": True,
        })


async def _api_script_merge_handler(request):
    """POST /api/script/merge — combine seg_idx with seg_idx+1; drop seg_idx+1.

    Body: {"seg_idx": int} — 0 <= seg_idx < n_segs - 1.
    Effect on script.json: seg_idx.fr = " ".join([segs[seg_idx].fr,
    segs[seg_idx+1].fr]).strip(); same for .en. seg_idx+1 is removed.
    Rows at > seg_idx+1 shift down by one; ids renumbered 0..N-1.
    Effect on memory: state._restart_required = True; state.segments
    NOT mutated.
    Response: 200 on success / 400 on bad seg_idx / 503 if no script
    loaded / 500 on I/O failure.
    """
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"error": "invalid JSON body"}, status=400)
    if not isinstance(body, dict):
        return web.json_response({"error": "body must be an object"}, status=400)
    seg_idx = body.get("seg_idx")
    # Upfront sanity (is int, >= 0). Upper-bound check (and require_next
    # for merge) happens inside the lock against disk state — see
    # _structural_validate_seg_idx docstring for the n_segs source rule.
    ok, err, status = _structural_validate_seg_idx(
        seg_idx, n_segs=None, require_next=False,
    )
    if not ok:
        return web.json_response(err, status=status)

    lock, script_path, backup_dir = await _structural_prepare(seg_idx)
    async with lock:
        try:
            backup_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            log.warning(f"script-merge: cannot create backup dir: {e}")
            return web.json_response(
                {"error": f"cannot create backup dir: {e}"}, status=500,
            )

        ts = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        backup_name = f"script.bak-{ts}.json"
        backup_path = backup_dir / backup_name
        try:
            if script_path.exists():
                shutil.copy2(str(script_path), str(backup_path))
            else:
                backup_path.write_text("{}", encoding="utf-8")
        except OSError as e:
            log.warning(f"script-merge: backup copy failed: {e}")
            return web.json_response(
                {"error": f"backup failed: {e}"}, status=500,
            )
        _script_edit_rotate_backups(backup_dir, keep=SCRIPT_EDIT_BACKUP_KEEP)

        try:
            if script_path.exists():
                with open(script_path, encoding="utf-8") as f:
                    script_data = json.load(f)
            else:
                script_data = {
                    "segments": [
                        {"id": s.id, "fr": s.fr, "en": s.en}
                        for s in state.segments
                    ],
                }
        except Exception as e:
            log.warning(f"script-merge: read script.json failed: {e}")
            return web.json_response(
                {"error": f"read script failed: {e}"}, status=500,
            )

        segs = script_data.get("segments")
        if not isinstance(segs, list):
            return web.json_response(
                {"error": "script.json missing segments array"}, status=500,
            )
        # Merge needs both seg_idx and seg_idx+1 to exist on disk
        # (must have a next neighbor to combine with).
        if not (0 <= seg_idx < len(segs) - 1):
            return web.json_response(
                {"error": f"seg_idx={seg_idx} out of range "
                          f"[0, {len(segs) - 1}) on disk — merge requires a "
                          f"next neighbor at seg_idx+1"},
                status=400,
            )

        # ── The actual mutation ─────────────────────────────────────
        # Concat FR/EN of seg_idx and seg_idx+1 with single space; trim.
        # Then drop seg_idx+1. Then renumber ids positionally 0..N-1.
        s_a = segs[seg_idx]
        s_b = segs[seg_idx + 1]
        fr_combined = (str(s_a.get("fr", "")) + " " + str(s_b.get("fr", ""))).strip()
        en_combined = (str(s_a.get("en", "")) + " " + str(s_b.get("en", ""))).strip()
        # Collapse any internal double-spaces created by the join
        # (e.g. "A.  " + " B." → "A.  B." → "A. B." after this pass).
        while "  " in fr_combined:
            fr_combined = fr_combined.replace("  ", " ")
        while "  " in en_combined:
            en_combined = en_combined.replace("  ", " ")
        segs[seg_idx]["fr"] = fr_combined
        segs[seg_idx]["en"] = en_combined
        # Preserve any other per-row keys from s_a (e.g.
        # hold_duration_seconds). s_b's extras are intentionally dropped.
        del segs[seg_idx + 1]
        for i, row in enumerate(segs):
            row["id"] = i
        script_data["segments"] = segs
        script_data["segment_count"] = len(segs)

        try:
            cl = script_data.get("changelog")
            if not isinstance(cl, list):
                cl = []
                script_data["changelog"] = cl
            cl.append({
                "date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "type": "merge",
                "seg_idx": int(seg_idx),
                "dropped_seg_idx": int(seg_idx) + 1,
                "by": "operator-ui",
            })
        except Exception as e:
            log.warning(f"script-merge: changelog append failed: {e}")

        try:
            _structural_write_and_flag(script_path, script_data)
        except OSError as e:
            log.warning(f"script-merge: atomic write failed: {e}")
            return web.json_response(
                {"error": f"write failed: {e}"}, status=500,
            )

        # 2026-05-11: auto-reindex pace_table.json. See split handler
        # for the rationale + math.
        _reindex_pace_table_on_disk("merge", int(seg_idx))

        try:
            await broadcast({
                "type": "script_structural_change",
                "action": "merge",
                "seg_idx": int(seg_idx),
                "n_segs": len(segs),
                "restart_required": True,
            })
        except Exception as e:
            log.warning(f"script-merge: WS broadcast failed: {e}")

        n_after = len(segs)
        n_before = n_after + 1
        log.info(
            f"script-merge: combined seg_idx={seg_idx} with {seg_idx+1}; "
            f"n_segs {n_before} -> {n_after}; restart_required=True; "
            f"backup={backup_name}"
        )
        return web.json_response({
            "action": "merge",
            "seg_idx": int(seg_idx),
            "n_segs": n_after,
            "backup": backup_name,
            "restart_required": True,
        })


def create_app():
    app = web.Application()
    app.router.add_get("/ws", ws_handler)
    # Explicit /config.json route MUST be registered before add_static so
    # aiohttp's longest-match resolver picks our no-cache handler instead of
    # the static fallback.
    app.router.add_get("/config.json", _config_json_handler)
    # Cockpit API (T5)
    app.router.add_get("/api/sessions", _api_sessions_handler)
    app.router.add_get("/api/sessions/current", _api_session_current_handler)
    app.router.add_get("/api/sessions/{session_id}", _api_session_by_id_handler)
    app.router.add_get("/api/thresholds", _api_thresholds_handler)
    app.router.add_get("/api/pace-table", _api_pace_table_handler)
    app.router.add_post("/api/goto-expected", _api_goto_expected_handler)
    app.router.add_post("/api/marks", _api_marks_handler)
    # Script Editor v1 (2026-05-09): operator-driven FR/EN text edits.
    # Spec: SCRIPT_EDITOR_V1_SPEC.md. Phase 1 = text-only (no
    # split/merge); the endpoint validates atomically, writes a
    # rolling backup, mutates state.segments in place, and broadcasts
    # `type:script_updated` so other clients reload.
    app.router.add_post("/api/script/edit", _api_script_edit_handler)
    # Script Editor v1 Phase 2 (2026-05-11): structural edits. Both
    # endpoints rewrite script.json on disk + set state._restart_required
    # = True. The server MUST be restarted before any new edits.
    app.router.add_post("/api/script/split", _api_script_split_handler)
    app.router.add_post("/api/script/merge", _api_script_merge_handler)
    # No-cache routes for the HTML pages — must be registered BEFORE
    # add_static so aiohttp's resolver picks them. Without this,
    # browsers happily serve stale admin.html/operator.html from cache,
    # making fixes invisible until a hard refresh.
    app.router.add_get("/admin.html",
                        _no_cache_html_handler_factory("admin.html"))
    app.router.add_get("/operator.html",
                        _no_cache_html_handler_factory("operator.html"))
    # Cockpit Mini v1 (2026-05-06): minimalist operator panel. Lives at
    # /cockpit-mini (no .html suffix per spec) and /cockpit-mini.html
    # (so deep-links from operator-side bookmarks still work). Same
    # no-cache pattern as operator.html — fixes shouldn't get stuck
    # behind a 304. Spec: COCKPIT_MINI_V1_SPEC.md.
    app.router.add_get("/cockpit-mini",
                        _no_cache_html_handler_factory("cockpit-mini.html"))
    app.router.add_get("/cockpit-mini.html",
                        _no_cache_html_handler_factory("cockpit-mini.html"))
    # Script Editor v1 (2026-05-09): /script-edit (no .html suffix per
    # the spec) and /script-edit.html for deep-link symmetry. Same
    # no-cache pattern as the other operator pages.
    app.router.add_get("/script-edit",
                        _no_cache_html_handler_factory("script-edit.html"))
    app.router.add_get("/script-edit.html",
                        _no_cache_html_handler_factory("script-edit.html"))
    app.router.add_static("/", BASE_DIR, show_index=False)
    return app

# ── Main ─────────────────────────────────────────────────────────
async def main():
    # Install the asyncio exception filter that silences ConnectionResetError
    # noise from abrupt WebSocket closes on Windows.
    try:
        asyncio.get_event_loop().set_exception_handler(_quiet_asyncio_handler)
    except Exception:
        pass
    import argparse
    parser = argparse.ArgumentParser(description=f"Hugo Surtitles v{__version__}")
    parser.add_argument("--model", default=None, help="Whisper model size")
    parser.add_argument("--script", default="script.json", help="Script JSON path")
    parser.add_argument("--no-script", action="store_true", help="Option A only")
    args = parser.parse_args()

    # Load script
    script_path = BASE_DIR / args.script
    if not args.no_script and script_path.exists():
        state.segments = load_script(str(script_path))
        # v5.5 B1: rare-token index for find_match's far-skip safety check
        state.token_freq, state.rare_threshold = _build_rare_token_index(state.segments)
    else:
        log.warning("No script — Option A only mode")

    # Tier 2 semantic matcher (optional — fails silently if model files missing).
    # Precomputes an embedding per segment once, cached to embeddings.npz and
    # invalidated automatically if the script content hash changes.
    if HAS_TIER2 and emb_tier2 is not None and CFG.get("tier2_enabled", True) and state.segments:
        emb_tier2.configure(
            threshold=CFG.get("tier2_threshold"),
            min_no_match_streak=CFG.get("tier2_min_no_match_streak"),
            max_skip=CFG.get("tier2_max_skip"),  # None if not in config → keeps embeddings.py default (15, Step 3 2026-05-11)
        )
        if emb_tier2.load_model_once():
            ok = emb_tier2.precompute_segment_embeddings(
                [{"id": s.id, "fr": s.fr} for s in state.segments]
            )
            if ok:
                log.info(
                    "Tier 2 semantic matcher: ACTIVE (%d embeddings, threshold=%.2f, streak>=%d)",
                    len(state.segments), emb_tier2.TIER2_THRESHOLD, emb_tier2.TIER2_MIN_NO_MATCH_STREAK,
                )
            else:
                log.warning("Tier 2 semantic matcher: DISABLED (precompute failed)")
        else:
            log.warning("Tier 2 semantic matcher: DISABLED (model not loaded — see MODELS_README.md)")
    else:
        log.info("Tier 2 semantic matcher: DISABLED (HAS_TIER2=%s, tier2_enabled=%s)",
                 HAS_TIER2, CFG.get("tier2_enabled", True))

    # T1.5 Phase 3c (2026-05-11) — BGE cross-encoder reranker. Lazy-loaded
    # at boot iff `t1_rerank_bge_enabled` AND model files + token cache
    # exist on disk. Graceful degrade on any failure (log warning,
    # `state._bge_reranker` stays None — the dispatcher treats None as
    # "BGE signal absent", so the system runs the closeness-only Phase 2
    # path unchanged). NEVER instantiate if the flag is OFF so a flag-off
    # boot doesn't pay the ~544 MB / ~1s model load cost.
    if CFG.get("t1_rerank_bge_enabled", False) and state.segments:
        try:
            from bge_rerank import BGEReranker, load_segment_tokens
            bge_model_dir = BASE_DIR / "models" / "bge-reranker-v2-m3"
            bge_token_cache_path = BASE_DIR / "bge_segment_tokens.npz"
            if not (bge_model_dir / "model.onnx").exists():
                log.warning(
                    "BGE reranker: DISABLED (model.onnx missing at %s). "
                    "Run `python tools/download_bge_model.py` to enable. "
                    "Falling back to Phase 2 closeness-only.",
                    bge_model_dir / "model.onnx",
                )
            elif not bge_token_cache_path.exists():
                log.warning(
                    "BGE reranker: DISABLED (token cache missing at %s). "
                    "Run `python tools/build_bge_segment_tokens.py` to enable.",
                    bge_token_cache_path,
                )
            else:
                _bge_tokens = load_segment_tokens(bge_token_cache_path)
                # Phase 3d (2026-05-11): validate token cache against the
                # current script.json. If the operator edited segments
                # after the cache was built, the BGE scores would compare
                # the live transcript against stale tokenizations. Disable
                # the reranker in that case — the operator can rebuild via
                # `python tools/build_bge_segment_tokens.py` and restart.
                from bge_rerank import validate_script_hash
                if not validate_script_hash(_bge_tokens, BASE_DIR / "script.json"):
                    log.warning(
                        "BGE reranker: DISABLED (token cache hash mismatch — "
                        "script.json was edited after cache was built). "
                        "Run `python tools/build_bge_segment_tokens.py` to "
                        "regenerate, then restart. Falling back to Phase 2 "
                        "closeness-only."
                    )
                    raise RuntimeError("BGE token cache stale")
                state._bge_reranker = BGEReranker(
                    model_dir=bge_model_dir,
                    tokens_cache=_bge_tokens,
                )
                # Warm the ORT graph once so the first real chunk doesn't
                # pay the cold-start cost. Best-effort; non-fatal on err.
                try:
                    state._bge_reranker.warm()
                except Exception as _warm_err:
                    log.warning("BGE reranker warm() failed (non-fatal): %s", _warm_err)
                log.info(
                    "BGE reranker: ACTIVE (model=%s, cache=%s, n_segments=%d)",
                    bge_model_dir.name,
                    bge_token_cache_path.name,
                    _bge_tokens.get("n_segments", -1),
                )
        except Exception as _bge_err:  # noqa: BLE001
            log.warning(
                "BGE reranker: DISABLED (init failed: %s). "
                "Falling back to Phase 2 closeness-only.",
                _bge_err,
            )
            state._bge_reranker = None
    else:
        log.info(
            "BGE reranker: DISABLED (t1_rerank_bge_enabled=%s)",
            CFG.get("t1_rerank_bge_enabled", False),
        )

    # Empirical pace table (Step 5b, 2026-05-05) — loaded if present.
    # Used as a fallback for emergency rescue when live pace is too stale.
    # Build with: python build_pace_table.py --logs logs/ --out pace_table.json
    pace_table_path = BASE_DIR / "pace_table.json"
    state._pace_table = _load_pace_table(pace_table_path)
    if state._pace_table:
        log.info(
            "Empirical pace table: LOADED (%d segments covered from %s)",
            len(state._pace_table), pace_table_path.name,
        )
    else:
        log.info(
            "Empirical pace table: NOT LOADED (file missing or empty at %s) — "
            "emergency rescue will rely on live pace only",
            pace_table_path,
        )

    # Audio recording (R1+R2, 2026-05-05) — lossless FLAC of the show
    # audio for post-show diagnostic analysis.
    rec_dir = BASE_DIR / CFG.get("recording_dir", "recordings")
    rec_retention = int(CFG.get("recording_retention_days", 14))
    rec_enabled = bool(CFG.get("recording_enabled", True))
    # GC old recordings BEFORE starting the new one — keeps disk bounded
    # without surprises mid-show.
    try:
        gc_old_recordings(rec_dir, retention_days=rec_retention)
    except Exception as _gc_err:
        log.warning(f"AudioRecorder GC failed (non-fatal): {_gc_err}")
    state._recorder = AudioRecorder(
        output_dir=rec_dir,
        sample_rate=CFG["sample_rate"],
        bitrate_kbps=int(CFG.get("recording_bitrate_kbps", 64)),  # ignored for FLAC
        enabled=rec_enabled,
    )
    state._recorder.start()
    if not state._recorder.is_active:
        log.info(
            "Audio recording: DISABLED (config or ffmpeg missing). "
            "Set recording_enabled=true and ensure ffmpeg in PATH."
        )

    # Initialize Whisper + VAD
    whisper = WhisperProcessor(model_size=args.model)
    whisper.load()
    vad = VADProcessor()

    # Store refs
    state._whisper = whisper
    state._vad = vad
    state._loop = asyncio.get_event_loop()

    # Create parallel pipeline (Optimization #3)
    pipeline = ParallelPipeline(whisper, vad)
    state._pipeline = pipeline

    # Create streaming audio pipeline (Optimization #1)
    streaming = StreamingAudioPipeline(
        process_fn=pipeline.submit,
        vad=vad,
        sample_rate=CFG["sample_rate"],
    )
    state._streaming = streaming

    # Audio capture → streaming pipeline + audio recorder
    def audio_callback(indata, frames, time_info, status):
        if status:
            log.warning(f"Audio: {status}")
        samples = indata[:, 0]
        streaming.feed(samples)
        # R1: also feed the recorder. .feed() is cheap and never raises;
        # on subprocess error it self-disables silently.
        if state._recorder is not None:
            state._recorder.feed(samples)

    # Start local mic (skip if sounddevice not available — e.g. ARM64 Windows)
    capture = None
    if not HAS_SOUNDDEVICE:
        log.warning(f"sounddevice not available — use /mic.html for browser mic (import error: {globals().get('_SD_IMPORT_ERROR', 'unknown')})")
    else:
        try:
            stream = sd.InputStream(
                samplerate=CFG["sample_rate"], channels=1, dtype='float32',
                blocksize=int(CFG["sample_rate"] * 0.1),
                callback=audio_callback,
            )
            stream.start()
            capture = stream
            state._local_stream = stream  # stored for exclusive-mic-mode pause/resume
            log.info("Local mic active")
        except Exception as e:
            log.warning(f"Local mic unavailable: {e} — use /mic.html")

    # Start web server
    port = CFG.get("display_port", 8765)
    app = create_app()
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", port)
    await site.start()

    log.info("=" * 60)
    log.info(f"HUGO SURTITLES v{__version__} — OPTIMIZED PIPELINE")
    log.info(f"Mode: {'B+A' if state.segments else 'A only'}")
    log.info(f"Segments: {len(state.segments)}")
    log.info(f"Optimizations: streaming VAD, speculative prompts, parallel workers")
    log.info(f"Display: http://localhost:{port}/display.html")
    log.info(f"Operator: http://localhost:{port}/operator.html")
    log.info(f"Remote mic: http://localhost:{port}/mic.html")

    # One-shot system probe — useful for triaging perf issues later.
    try:
        import platform
        ram_gb = None
        try:
            if platform.system() == "Windows":
                import ctypes
                class MEMORYSTATUSEX(ctypes.Structure):
                    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                                ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
                stat = MEMORYSTATUSEX(); stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
                ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
                ram_gb = stat.ullTotalPhys / (1024 ** 3)
            else:
                import resource
                # Mac/Linux fallback via sysconf
                import os as _os
                pages = _os.sysconf("SC_PHYS_PAGES")
                page_size = _os.sysconf("SC_PAGE_SIZE")
                ram_gb = pages * page_size / (1024 ** 3)
        except Exception:
            pass
        log.info(f"Host: {platform.node()} — {platform.system()} {platform.release()} ({platform.machine()})")
        log.info(f"CPU: {platform.processor() or 'unknown'} — {os.cpu_count()} logical cores")
        if ram_gb:
            log.info(f"RAM: {ram_gb:.1f} GB")
    except Exception as e:
        log.info(f"Specs probe failed: {e}")
    log.info("=" * 60)

    # T4 (2026-05-05): cockpit session metadata. Allocate a session ID
    # at server boot and write periodic snapshots so the cockpit can load
    # the current session even after a server restart, and past sessions
    # can be browsed/replayed.
    cockpit_session_id = generate_session_id()
    cockpit_session_started_iso = datetime.datetime.now().isoformat(
        timespec="seconds")
    cockpit_sessions_dir = BASE_DIR / "sessions"
    cockpit_session_path = cockpit_sessions_dir / f"{cockpit_session_id}.json"
    log.info(f"Cockpit session: {cockpit_session_id}")
    # Stash the session id on state so REST handlers can find it
    state._cockpit_session_id = cockpit_session_id
    state._cockpit_session_started_iso = cockpit_session_started_iso
    state._cockpit_session_path = cockpit_session_path

    # Step 6 (2026-05-05): periodic "expected position" broadcast for the
    # operator UI. Runs every other tick (~2s) — the dashboard updates the
    # "Expected: seg N" indicator and rescue stats even during silence.
    # T2 (2026-05-05): also samples telemetry every 1s for the cockpit's
    # cascade + position time series.
    # T4 (2026-05-05): every 30 ticks (~30s) snapshot the session JSON to
    # disk so a crash doesn't lose telemetry.
    expected_broadcast_counter = 0
    snapshot_counter = 0
    try:
        while state.running:
            await asyncio.sleep(1)

            # Joris (2026-05-06): pause = stop-the-world. Skip the entire
            # tick when paused — no telemetry sample (would record stale
            # expected_seg), no expected broadcast (cockpit would think
            # the show kept advancing), no snapshot. handle_operator_command
            # shifts all monotonic anchors forward on resume so this gap
            # is invisible to downstream projections.
            if state.paused:
                continue

            # T2: telemetry tick — every 1s sample cascade + position +
            # expected for the cockpit timeline. Cheap (just appends to a
            # bounded deque).
            now_mono = time.monotonic()
            try:
                ep = _compute_expected_for_broadcast(state, now_mono)
                if ep is None:
                    record_periodic_sample(state, ts=now_mono,
                                            expected_seg=None,
                                            expected_source=None,
                                            expected_conf=0.0)
                else:
                    record_periodic_sample(state, ts=now_mono,
                                            expected_seg=ep.get("expected_seg"),
                                            expected_source=ep.get("pace_source"),
                                            expected_conf=ep.get("confidence", 0.0))
            except Exception as _t2err:
                log.debug(f"telemetry sample error (suppressed): {_t2err}")

            # Periodic expected-position broadcast (every other 1s tick → 2s)
            #
            # Cockpit Mini v1 (2026-05-06): we now also merge the
            # compute_cockpit_mini_payload fields (min_confidence_now,
            # forward_reach_now, tier, current_seg, expected_seg,
            # matched_recently, ts) into the same broadcast so the new
            # /cockpit-mini page can render off the same WS message the
            # existing /operator panel reads. Spec: COCKPIT_MINI_V1_SPEC.md.
            #
            # _compute_expected_for_broadcast returns None pre-anchor;
            # the cockpit-mini helper always returns a dict, so we still
            # broadcast in that case (the existing operator UI already
            # handles `expected_seg === null` gracefully).
            expected_broadcast_counter += 1
            if expected_broadcast_counter >= 2:
                expected_broadcast_counter = 0
                try:
                    bcast_now = time.monotonic()
                    payload = _compute_expected_for_broadcast(state, bcast_now)
                    mini = compute_cockpit_mini_payload(state, bcast_now)
                    if state.websocket_clients:
                        # Merge order matters: the cockpit_mini payload
                        # also contains expected_seg derived from the
                        # search overlay, but the operator panel expects
                        # the existing helper's expected_seg (live/
                        # empirical pace). When `payload` is present we
                        # let it override the overlay-derived expected_seg
                        # to preserve the existing /operator contract.
                        msg = {"type": "expected", **mini}
                        if payload is not None:
                            msg.update(payload)
                        await broadcast(msg)
                except Exception as _e:
                    # Never let UI broadcast failures crash the main loop.
                    log.debug(f"expected broadcast error (suppressed): {_e}")

            # T4 (2026-05-05): periodic session snapshot to disk (~30s).
            # Cheap (low-thousands of dict entries serialized to JSON);
            # protects against crash data loss.
            snapshot_counter += 1
            if snapshot_counter >= 30:
                snapshot_counter = 0
                try:
                    write_session_snapshot(
                        state, cockpit_session_path,
                        session_id=cockpit_session_id,
                        started_at_iso=cockpit_session_started_iso,
                        version=__version__,
                        config=dict(CFG),
                    )
                except Exception as _snap_err:
                    log.debug(f"session snapshot error (suppressed): {_snap_err}")

            # ── Exclusive mic mode: resume local mic if browser audio stopped ──
            # If the browser mic hasn't sent a frame in >2s, assume the user
            # stopped it / closed the tab, and resume the local sounddevice
            # stream so local mic takes back over automatically.
            if (state._local_paused
                    and state._remote_last_ts > 0
                    and time.monotonic() - state._remote_last_ts > 2.0):
                try:
                    # Flush pipeline buffer (may contain stale browser audio)
                    streaming = getattr(state, '_streaming', None)
                    if streaming:
                        with streaming.lock:
                            streaming.buffer = []
                            streaming.silence_counter = 0
                            streaming.speech_detected = False
                    if state._local_stream:
                        state._local_stream.start()
                    state._local_paused = False
                    log.info("Local mic resumed — browser mic inactive for 2s (exclusive mode)")
                except Exception as e:
                    log.warning(f"Failed to resume local mic: {e}")
    except (KeyboardInterrupt, asyncio.CancelledError):
        log.info("Shutting down...")
    finally:
        state.running = False
        if capture:
            capture.stop()
            capture.close()
        # R1: stop the recorder before runner.cleanup so ffmpeg finalizes
        # the FLAC and the .partial → .flac rename happens. Idempotent and
        # safe even if recorder was disabled.
        if state._recorder is not None:
            try:
                state._recorder.stop()
            except Exception as _rec_err:
                log.warning(f"AudioRecorder shutdown error (non-fatal): {_rec_err}")
        # T4: final cockpit session snapshot — ensures we always have a
        # complete file on disk even if the periodic snapshot was due
        # within the next 30s. Idempotent and safe.
        try:
            if state._cockpit_session_path is not None:
                write_session_snapshot(
                    state, state._cockpit_session_path,
                    session_id=state._cockpit_session_id,
                    started_at_iso=state._cockpit_session_started_iso,
                    version=__version__,
                    config=dict(CFG),
                )
                log.info(f"Cockpit session saved: {state._cockpit_session_id}")
        except Exception as _snap_err:
            log.warning(f"Final session snapshot error (non-fatal): {_snap_err}")
        await runner.cleanup()
        if state.log_entries:
            log_path = BASE_DIR / f"rehearsal_log_{time.strftime('%Y%m%d_%H%M%S')}.json"
            with open(log_path, "w", encoding="utf-8") as f:
                json.dump(state.log_entries, f, indent=2, ensure_ascii=False)
            log.info(f"Rehearsal log saved: {log_path}")

if __name__ == "__main__":
    asyncio.run(main())
