#!/usr/bin/env python3
"""Build a ground-truth pace_table from an actual show WAV.

Replaces the previous build_pace_table.py approach (median across past
matcher logs), which inherited every bug the matcher had at the time:
- missed segments → no pace_table entry
- false-positive matches → wrong timestamps in pace_table
- music interludes averaged out across shows that had/didn't have them

This script instead aligns the SCRIPT itself to the WAV directly:

  Phase 1 (offline transcription)
    Stream the WAV through Parakeet TDT v3 with timestamps in 60s chunks
    (30s overlap to avoid losing tokens at chunk boundaries). Output:
    one big (token, t) sequence covering the whole show.

  Phase 2 (forced alignment)
    For each script segment, search the token sequence for the segment's
    word sequence using fuzzy matching (handles Parakeet errors —
    "ténèbres" might come out as "tenavre", "Toulon" as "tu loin", etc.).
    Pick the best alignment window; record its start/end audio time.

  Phase 3 (pace_table output)
    Same JSON schema as build_pace_table.py for a drop-in replacement:
      pace_table[seg_idx] = start_audio_time_s

    Includes per-segment confidence (how well the alignment matched) so
    consumers can flag low-confidence entries.

The result is independent of the live matcher's history. Music gaps,
scene transitions, actor pauses for emphasis — all captured exactly
as they were in THIS performance.

Usage:
    python build_pace_table_from_wav.py \\
        --wav recordings/2026-05-06_18-45-55_adb3a3f5.wav.partial \\
        --script script.json \\
        --out pace_table.json

Optionally:
    --start 0      Skip pre-show silence (audio offset in seconds)
    --chunk 60     Transcription chunk duration in seconds
    --overlap 30   Overlap between chunks (re-transcribe boundary words)
    --quiet        Suppress per-chunk progress logs
"""
import argparse
import json
import re
import sys
import time
import unicodedata
import wave
from datetime import datetime
from pathlib import Path
from typing import Optional


def normalize_word(s: str) -> str:
    """Lowercase, strip accents and punctuation. Used for fuzzy matching
    between Parakeet output and script text."""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-z0-9]+", "", s.lower())
    return s


def script_words(seg_fr: str) -> list[str]:
    """Tokenize a script seg's FR text into normalized words. Used as the
    target for forced alignment."""
    return [normalize_word(w) for w in seg_fr.split() if normalize_word(w)]


def transcribe_wav(wav_path: Path, start_s: float, chunk_s: float,
                    overlap_s: float, verbose: bool) -> list[tuple[str, float]]:
    """Transcribe the WAV in chunks, return [(token, abs_t_seconds), ...]
    covering the whole show.

    Overlapping chunks: each chunk starts (chunk_s - overlap_s) after the
    previous one. Tokens from the overlap region are de-duplicated by
    timestamp (we keep tokens from the EARLIER chunk where the overlap
    was the END, dropping duplicates from the START of the next).
    """
    import numpy as np
    import onnx_asr

    # CoreMLExecutionProvider has a known memory leak with this model
    # ("Context leak detected, CoreAnalytics returned false" on every chunk).
    # Inference time grows from 16s to 150s+ within the first few chunks and
    # RAM balloons past 10 GB. Force CPU provider for stable runs.
    print("Loading Parakeet model (CPU only)...", file=sys.stderr, flush=True)
    t0 = time.time()
    m = onnx_asr.load_model(
        "nemo-parakeet-tdt-0.6b-v3",
        quantization="int8",
        providers=["CPUExecutionProvider"],
    )
    adapter = m.with_timestamps()
    print(f"  loaded in {time.time()-t0:.1f}s", file=sys.stderr, flush=True)

    with wave.open(str(wav_path), "rb") as w:
        if w.getframerate() != 16000:
            raise SystemExit(f"WAV must be 16kHz, got {w.getframerate()}")
        if w.getnchannels() != 1:
            raise SystemExit(f"WAV must be mono, got {w.getnchannels()} channels")
        if w.getsampwidth() != 2:
            raise SystemExit(f"WAV must be 16-bit PCM, got {w.getsampwidth()*8}-bit")

        total_samples = w.getnframes()
        total_s = total_samples / 16000
        print(f"WAV: {total_s/60:.1f} min, starting at {start_s}s", file=sys.stderr, flush=True)

        all_tokens: list[tuple[str, float]] = []
        chunk_advance = chunk_s - overlap_s

        n_chunks = int((total_s - start_s) / chunk_advance) + 1
        chunk_i = 0
        cur_start = start_s

        while cur_start < total_s:
            chunk_end = min(cur_start + chunk_s, total_s)
            duration = chunk_end - cur_start
            if duration < 1.0:
                break

            w.setpos(int(cur_start * 16000))
            n_samples = int(duration * 16000)
            raw = w.readframes(n_samples)
            audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

            t0 = time.time()
            try:
                result = adapter.recognize(audio, sample_rate=16000)
                infer_s = time.time() - t0
            except Exception as e:
                print(f"  chunk {chunk_i} {cur_start:.0f}s ERROR: {e}",
                      file=sys.stderr, flush=True)
                cur_start += chunk_advance
                chunk_i += 1
                continue

            tokens = list(result.tokens)
            timestamps = list(result.timestamps)
            n_new = 0
            for tok, ts_local in zip(tokens, timestamps):
                ts_abs = cur_start + ts_local
                # De-dupe overlap region: only accept tokens past the latest
                # one we already kept (within a small jitter tolerance).
                if all_tokens and ts_abs <= all_tokens[-1][1] + 0.05:
                    continue
                all_tokens.append((tok, ts_abs))
                n_new += 1

            if verbose:
                preview = result.text[:60].replace("\n", " ")
                print(f"  chunk {chunk_i+1}/{n_chunks} t={cur_start:.0f}-{chunk_end:.0f}s "
                      f"infer={infer_s:.1f}s  tokens={n_new}/{len(tokens)} "
                      f"preview={preview!r}", file=sys.stderr, flush=True)

            cur_start += chunk_advance
            chunk_i += 1

    print(f"\nTotal tokens: {len(all_tokens)}", file=sys.stderr, flush=True)
    return all_tokens


def merge_subwords(tokens_with_ts: list[tuple[str, float]]
                    ) -> list[tuple[str, float, float]]:
    """Parakeet emits sub-word tokens; merge consecutive ones into words.

    Heuristic: a new word starts when the token begins with a space (or is
    the first token). Output: [(word, start_t, end_t), ...] with normalized
    word forms (no accents, no punctuation, lowercase) for matching.
    """
    if not tokens_with_ts:
        return []
    words: list[tuple[str, float, float]] = []
    cur_pieces: list[str] = []
    cur_start: float = 0.0
    cur_end: float = 0.0
    for tok, ts in tokens_with_ts:
        # Pieces that begin with a space (or are first) start a new word
        starts_word = tok.startswith(" ") or not cur_pieces
        if starts_word and cur_pieces:
            # Flush current word
            joined = "".join(cur_pieces)
            norm = normalize_word(joined)
            if norm:
                words.append((norm, cur_start, cur_end))
            cur_pieces = []
        if starts_word:
            cur_start = ts
        cur_pieces.append(tok)
        cur_end = ts
    if cur_pieces:
        joined = "".join(cur_pieces)
        norm = normalize_word(joined)
        if norm:
            words.append((norm, cur_start, cur_end))
    return words


# Common French stop-words. These show up in nearly every script segment
# and in nearly every Parakeet output, so set-based scoring on them gives
# false positives. Score weighting downweights them so rare/distinctive
# words (proper nouns, verbs, content words) drive the alignment decision.
_STOP_WORDS = frozenset({
    "je", "tu", "il", "elle", "on", "nous", "vous", "ils", "elles",
    "le", "la", "les", "un", "une", "des", "du", "de", "et", "ou",
    "a", "au", "aux", "en", "dans", "sur", "pour", "par", "avec",
    "ne", "pas", "ni", "que", "qui", "se", "ce", "cette", "ces",
    "mon", "ma", "mes", "ton", "ta", "tes", "son", "sa", "ses",
    "notre", "votre", "leur", "leurs", "y", "lui",
    "est", "sont", "etait", "etaient", "ai", "as", "ont", "avoir",
    "etre", "fait", "faire", "dit", "dire", "tout", "tous", "toute",
    "si", "mais", "puis", "donc", "alors", "car", "ainsi",
    "moi", "toi", "soi", "me", "te", "nous", "vous", "le", "la",
    "ce", "cela", "cet", "cette", "ceci", "celui", "celle",
    "plus", "moins", "tres", "peu", "bien", "trop", "encore",
    "deja", "jamais", "toujours", "souvent", "ici", "la", "ou",
    "n", "l", "d", "j", "s", "m", "t", "c", "qu",  # contracted forms
})


def _word_weight(w: str) -> float:
    """Stop-words contribute 0.2; content words contribute 1.0. This makes
    set-based scoring lean on rare/distinctive vocabulary."""
    return 0.2 if w in _STOP_WORDS else 1.0


def align_segment_to_words(seg_words: list[str],
                            audio_words: list[tuple[str, float, float]],
                            search_start_idx: int,
                            search_window: int,
                            min_score: float = 0.5,
                            tail_guard: int = 50) -> Optional[tuple[int, int, float]]:
    """Find the best alignment of `seg_words` in `audio_words[search_start_idx:search_start_idx+search_window]`.

    Returns (best_start_idx, best_end_idx, score) or None if no alignment
    is plausible. Score is the weighted fraction of seg_words that matched.

    Weighted scoring: stop-words count for 0.2, content words for 1.0. So
    a 5-word segment with 3 stop-words and 2 content words scores 1.0 only
    if all 5 are present; the 2 content words alone score 2.0/(0.2*3+1.0*2)
    = 2.0/2.6 = 0.77. This prevents false matches on ubiquitous words like
    "je", "ne", "pas".

    Tail-guard: refuse to align if the candidate match starts within
    `tail_guard` words of the audio buffer end. The algorithm previously
    collapsed many late segments to the very last second when audio ran
    out (ghost matches on stop-words at the buffer edge).
    """
    if not seg_words:
        return None
    n_seg = len(seg_words)
    # Audio window length: seg word count × 1.5 (allow some Parakeet
    # insertions/dropped tokens). Lower bound 5 words.
    audio_win = max(5, int(n_seg * 1.5) + 2)

    end_search = min(len(audio_words), search_start_idx + search_window)
    # Tail-guard: don't pick a start within `tail_guard` words of the
    # audio buffer end. Past that, we're matching scraps.
    tail_cutoff = max(0, len(audio_words) - tail_guard)
    end_search = min(end_search, tail_cutoff)
    best_start = -1
    best_end = -1
    best_score = 0.0

    # Pre-compute weighted denominator for normalization
    seg_total_weight = sum(_word_weight(w) for w in seg_words)
    if seg_total_weight <= 0:
        return None

    for start in range(search_start_idx, end_search):
        win = audio_words[start:start + audio_win]
        if not win:
            break
        win_set = set(w for w, _, _ in win)
        # Weighted match: each seg_word that appears in the window contributes
        # its weight (0.2 for stop-words, 1.0 for content words).
        matched_weight = sum(_word_weight(w) for w in seg_words if w in win_set)
        score = matched_weight / seg_total_weight
        if score > best_score:
            best_score = score
            best_start = start
            best_end = start + len(win) - 1

    if best_score < min_score:
        # Below threshold — no plausible alignment
        return None
    return (best_start, best_end, best_score)


def build_pace_table(wav_path: Path, script_path: Path, start_s: float,
                       chunk_s: float, overlap_s: float, verbose: bool
                       ) -> dict:
    """Run the full pipeline: transcribe → align → output pace_table dict."""
    # Phase 1: offline transcription
    print("\n=== Phase 1: offline transcription ===", file=sys.stderr, flush=True)
    tokens_with_ts = transcribe_wav(wav_path, start_s, chunk_s, overlap_s, verbose)
    audio_words = merge_subwords(tokens_with_ts)
    print(f"\nMerged into {len(audio_words)} words", file=sys.stderr, flush=True)

    # Phase 2: load script + align
    print("\n=== Phase 2: alignment ===", file=sys.stderr, flush=True)
    script = json.loads(script_path.read_text())
    segments = script.get("segments", [])
    n_segs = len(segments)
    print(f"Script: {n_segs} segments", file=sys.stderr, flush=True)

    pace_table: dict[int, float] = {}
    confidences: dict[int, float] = {}
    cursor = 0  # forward-only audio_words index
    cursor_window = 600  # how far ahead to search for each seg

    aligned = 0
    skipped: list[int] = []
    for seg_idx, seg in enumerate(segments):
        seg_words_norm = script_words(seg.get("fr", ""))
        if not seg_words_norm:
            skipped.append(seg_idx)
            continue
        # Adaptive search window: longer for early segs (where we might
        # not know exactly where the show started), tighter once we're
        # locked in.
        win = cursor_window
        result = align_segment_to_words(seg_words_norm, audio_words, cursor, win)
        if result is None:
            # Try wider search before giving up
            result = align_segment_to_words(seg_words_norm, audio_words,
                                              cursor, win * 2)
        if result is None:
            skipped.append(seg_idx)
            continue
        start_idx, end_idx, score = result
        start_t = audio_words[start_idx][1]
        pace_table[seg_idx] = round(start_t, 2)
        confidences[seg_idx] = round(score, 2)
        cursor = start_idx + 1  # advance forward-only
        aligned += 1
        if verbose and seg_idx % 50 == 0:
            print(f"  seg {seg_idx:3d} t={start_t:7.1f}s  score={score:.2f} "
                  f"FR={seg.get('fr','')[:50]!r}", file=sys.stderr, flush=True)

    print(f"\nAligned: {aligned}/{n_segs}  skipped: {len(skipped)}",
          file=sys.stderr, flush=True)
    if skipped:
        print(f"  First 10 skipped seg_idx: {skipped[:10]}",
              file=sys.stderr, flush=True)

    # Phase 3a: Linear interpolation for skipped segments.
    #
    # The matcher's `_compute_empirical_expected_seg` does a closest-anchor
    # scan over the pace_table. With sparse anchors (only 144/628 here),
    # `expected_seg` jumps in chunks rather than advancing smoothly — the
    # closest anchor doesn't change for 30-60s at a time, causing false
    # rescue triggers. Backfill: every skipped seg gets a time linearly
    # interpolated between its bracketing anchors. Edge cases:
    #   - Skipped segs before the first anchor: extrapolate backward at
    #     same average pace as the first known stretch (or 0 if no stretch).
    #   - Skipped segs after the last anchor: extrapolate forward at the
    #     last known average pace.
    aligned_segs = sorted(pace_table.keys())
    if aligned_segs:
        # Estimate average seconds-per-seg from the densest known stretch
        # (use the median pace across all consecutive aligned-anchor pairs).
        pair_paces = []
        for i in range(len(aligned_segs) - 1):
            a, b = aligned_segs[i], aligned_segs[i + 1]
            pair_paces.append((pace_table[b] - pace_table[a]) / (b - a))
        pair_paces.sort()
        median_pace = pair_paces[len(pair_paces) // 2] if pair_paces else 5.0

        # Backward extrapolation: segs before first aligned anchor
        first_aligned = aligned_segs[0]
        first_t = pace_table[first_aligned]
        for s in range(first_aligned):
            est_t = max(0.0, first_t - (first_aligned - s) * median_pace)
            pace_table[s] = round(est_t, 2)
            confidences[s] = 0.0  # interpolated, no real audio match

        # Forward fill: segs between aligned anchors
        for i in range(len(aligned_segs) - 1):
            a, b = aligned_segs[i], aligned_segs[i + 1]
            t_a, t_b = pace_table[a], pace_table[b]
            for s in range(a + 1, b):
                # Linear interpolation
                frac = (s - a) / (b - a)
                pace_table[s] = round(t_a + frac * (t_b - t_a), 2)
                confidences[s] = 0.0  # interpolated

        # Forward extrapolation: segs after last aligned anchor
        last_aligned = aligned_segs[-1]
        last_t = pace_table[last_aligned]
        for s in range(last_aligned + 1, n_segs):
            est_t = last_t + (s - last_aligned) * median_pace
            pace_table[s] = round(est_t, 2)
            confidences[s] = 0.0  # interpolated

    n_filled = len(pace_table)
    print(f"After interpolation: {n_filled}/{n_segs} segments have timestamps",
          file=sys.stderr, flush=True)

    # Phase 3b: normalize so seg 0 is at t=0 (show-relative, matches old
    # pace_table.json schema).
    if 0 in pace_table:
        offset = pace_table[0]
        if offset != 0:
            print(f"Normalizing: subtracting offset {offset:.1f}s "
                  f"(seg 0 at t={offset:.1f}s in audio → t=0 in pace_table)",
                  file=sys.stderr, flush=True)
            pace_table = {s: round(t - offset, 2) for s, t in pace_table.items()}

    # Phase 3c: build output
    runtime_s = audio_words[-1][1] if audio_words else 0
    return {
        "schema_version": 2,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "method": "wav-aligned-interpolated",
        "source_wav": str(wav_path),
        "n_segments": n_segs,
        "n_aligned": aligned,
        "n_skipped": len(skipped),
        "n_interpolated": n_filled - aligned,
        "skipped_seg_idx": skipped,
        "show_runtime_seconds_p50": float(runtime_s),
        "pace_table": {str(k): v for k, v in sorted(pace_table.items())},
        "alignment_confidence": {str(k): v for k, v in sorted(confidences.items())},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", type=Path, required=True,
                     help="path to 16kHz mono WAV file (the show recording)")
    ap.add_argument("--script", type=Path, required=True,
                     help="path to script.json (the canonical text)")
    ap.add_argument("--out", type=Path, required=True,
                     help="output JSON path (replaces pace_table.json)")
    ap.add_argument("--start", type=float, default=0.0,
                     help="WAV offset in seconds to start transcription")
    ap.add_argument("--chunk", type=float, default=60.0,
                     help="transcription chunk duration in seconds")
    ap.add_argument("--overlap", type=float, default=30.0,
                     help="overlap between chunks (re-transcribe boundary)")
    ap.add_argument("--quiet", action="store_true",
                     help="suppress per-chunk progress logs")
    args = ap.parse_args()

    if args.overlap >= args.chunk:
        raise SystemExit("--overlap must be less than --chunk")

    if not args.wav.exists():
        raise SystemExit(f"WAV not found: {args.wav}")
    if not args.script.exists():
        raise SystemExit(f"Script not found: {args.script}")

    pace = build_pace_table(args.wav, args.script,
                              args.start, args.chunk, args.overlap,
                              verbose=not args.quiet)

    args.out.write_text(json.dumps(pace, ensure_ascii=False, indent=2))
    print(f"\nWrote {args.out}", file=sys.stderr)
    print(f"  Aligned {pace['n_aligned']}/{pace['n_segments']} segments")
    print(f"  Show runtime: {pace['show_runtime_seconds_p50']:.0f}s "
          f"({pace['show_runtime_seconds_p50']/60:.1f} min)")


if __name__ == "__main__":
    main()
