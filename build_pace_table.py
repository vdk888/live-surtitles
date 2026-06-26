#!/usr/bin/env python3
"""Build an empirical pace table from past show logs.

Output: a JSON file mapping segment_idx → median elapsed-seconds-since-show-start
across all detected "real show" sessions in the input logs.

Usage:
    python build_pace_table.py --logs logs/ --out pace_table.json [--min-matches 200]

A "real show" session is identified by:
  - At least MIN_MATCHES (default 200) MATCH log lines
  - The first 5 successful matches form a monotonic non-decreasing seg sequence
    starting at seg_idx ≤ SHOW_START_MAX_FIRST_SEG (default 2)

The pace_table is meant to be loaded by server.py for emergency-rescue
fallback when the live pace estimate is too stale to trust. Step 5b of
the emergency-rescue feature plan.

Output JSON format:
{
  "schema_version": 1,
  "generated_at": "2026-05-05T...",
  "n_shows": 4,
  "n_segments": 627,
  "show_runtime_seconds_p50": 4500,
  "show_runtime_seconds_p10": 4200,
  "show_runtime_seconds_p90": 4900,
  "pace_table": {
    "0": 5.2,
    "1": 11.4,
    "2": 18.7,
    ...
  },
  "source_logs": ["logs/your-session.log", ...]
}

For segments with no observations across any show, the table is left
sparse — the consumer (server.py) interpolates linearly.
"""
import argparse
import json
import re
import statistics
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

# ── Config ──────────────────────────────────────────────────────
SESSION_BOUNDARY_PATTERN = re.compile(r"Loaded \d+ segments")
# MATCH [B] seg=112 conf=0.95 skip=0 [0.1s]: ...
# MATCH [B2-semantic] seg=111 sim=0.72 [0.1s]: ...
# MATCH [B3-rescue] seg=... (not in past logs but future-proof)
MATCH_PATTERN = re.compile(
    r"^(\d{2}:\d{2}:\d{2})\s+\[INFO\]\s+MATCH\s+\[(B|B2-semantic|B3-rescue)\]\s+seg=(\d+)"
)
DEFAULT_MIN_MATCHES = 400      # min match count to qualify as a "real show"
                                # (rehearsals run 200-300; real shows ≥ 500)
DEFAULT_MIN_RUNTIME_S = 3000   # 50 min — adjust to your production runtime;
                                # filters out partial-show rehearsals.
                                # Override via --min-runtime for shorter plays.
SHOW_START_MAX_FIRST_SEG = 2   # same as server.py SHOW_START_MAX_FIRST_SEG
SHOW_START_LOOKAHEAD = 5       # check first N matches form monotonic run


def parse_session_boundaries(log_path: Path) -> list[tuple[int, int]]:
    """Return [(start_line, end_line), ...] one tuple per session in the log.
    Sessions are demarcated by 'Loaded N segments' lines. Lines are 1-indexed.
    """
    boundaries = []
    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, 1):
            if SESSION_BOUNDARY_PATTERN.search(line):
                boundaries.append(i)
    if not boundaries:
        return []
    # Each session runs from its start line to the line BEFORE the next session
    # (or EOF for the last session).
    sessions = []
    for j, start in enumerate(boundaries):
        end = boundaries[j + 1] - 1 if j + 1 < len(boundaries) else 10**12
        sessions.append((start, end))
    return sessions


def parse_match_lines(log_path: Path, start_line: int, end_line: int
                       ) -> list[tuple[str, int]]:
    """Return [(HH:MM:SS, seg_idx), ...] for MATCH lines in [start_line, end_line]."""
    matches = []
    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, 1):
            if i < start_line:
                continue
            if i > end_line:
                break
            m = MATCH_PATTERN.search(line)
            if m:
                matches.append((m.group(1), int(m.group(3))))
    return matches


def hms_to_session_seconds(matches: list[tuple[str, int]]) -> list[tuple[float, int]]:
    """Convert (HH:MM:SS, seg_idx) → (elapsed_seconds_from_first_match, seg_idx).

    Handles midnight crossing: if HH:MM:SS goes backwards, assume +24h.
    Returns a list aligned to the input.
    """
    if not matches:
        return []
    out = []
    first_hms = matches[0][0]
    first_dt = datetime.strptime(first_hms, "%H:%M:%S")
    last_dt = first_dt
    cumulative_offset = timedelta(0)
    for hms, seg in matches:
        dt = datetime.strptime(hms, "%H:%M:%S")
        # Detect midnight crossing — if current dt earlier than last dt, add 24h
        candidate = dt + cumulative_offset
        if candidate < last_dt:
            cumulative_offset += timedelta(days=1)
            candidate = dt + cumulative_offset
        elapsed = (candidate - first_dt).total_seconds()
        out.append((elapsed, seg))
        last_dt = candidate
    return out


def is_real_show(session_matches: list[tuple[float, int]],
                  min_matches: int,
                  min_runtime_s: float) -> bool:
    """Apply the show-start heuristic: enough matches, long enough runtime,
    AND first N form a monotonic non-decreasing run starting at
    seg ≤ SHOW_START_MAX_FIRST_SEG."""
    if len(session_matches) < min_matches:
        return False
    if not session_matches:
        return False
    runtime = session_matches[-1][0]
    if runtime < min_runtime_s:
        return False
    head = session_matches[:SHOW_START_LOOKAHEAD]
    if head[0][1] > SHOW_START_MAX_FIRST_SEG:
        return False
    for i in range(1, len(head)):
        if head[i][1] < head[i - 1][1]:
            return False
    return True


def session_fingerprint(session_matches: list[tuple[float, int]]) -> tuple:
    """Return a tuple uniquely identifying a session's match content,
    so we can dedupe across rolling-buffer log files. We use the first
    20 (elapsed, seg) pairs rounded — different sessions almost never
    align at this granularity."""
    head = tuple(
        (round(t, 1), s) for t, s in session_matches[:20]
    )
    return head


def build_pace_table(real_shows: list[list[tuple[float, int]]]
                      ) -> dict:
    """Aggregate per-segment elapsed times across all real shows.

    For each segment seen in any show, compute median elapsed-since-start.
    A show may visit a segment more than once (matcher slips); we keep the
    FIRST visit per show (the actor passing through it the first time).
    """
    seg_to_elapsed_per_show: dict[int, list[float]] = {}
    show_runtimes: list[float] = []
    for show in real_shows:
        seen_segs: set[int] = set()
        for elapsed, seg in show:
            if seg in seen_segs:
                continue
            seen_segs.add(seg)
            seg_to_elapsed_per_show.setdefault(seg, []).append(elapsed)
        if show:
            show_runtimes.append(show[-1][0])
    pace_table = {
        str(seg): round(statistics.median(times), 2)
        for seg, times in seg_to_elapsed_per_show.items()
    }
    return pace_table, show_runtimes


def percentile(values: list[float], pct: int) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round((pct / 100.0) * (len(s) - 1)))))
    return s[k]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", type=Path, default=Path("logs"))
    ap.add_argument("--out", type=Path, default=Path("pace_table.json"))
    ap.add_argument("--min-matches", type=int, default=DEFAULT_MIN_MATCHES)
    ap.add_argument("--min-runtime", type=float, default=DEFAULT_MIN_RUNTIME_S,
                    help="Minimum session runtime in seconds to qualify as a real show")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    if not args.logs.exists():
        print(f"ERROR: logs dir not found: {args.logs}", file=sys.stderr)
        return 1

    log_files = sorted(args.logs.glob("*.log")) + sorted(args.logs.glob("*.log.1"))
    log_files = [p for p in log_files if p.is_file()]
    if not log_files:
        print(f"ERROR: no .log files in {args.logs}", file=sys.stderr)
        return 1

    real_shows: list[list[tuple[float, int]]] = []
    source_logs: list[str] = []
    seen_fingerprints: set[tuple] = set()
    skip_count = 0
    dedup_count = 0
    for log_path in log_files:
        sessions = parse_session_boundaries(log_path)
        if not sessions:
            continue
        for start, end in sessions:
            matches = parse_match_lines(log_path, start, end)
            if not matches:
                continue
            session_matches = hms_to_session_seconds(matches)
            if is_real_show(session_matches, args.min_matches, args.min_runtime):
                fp = session_fingerprint(session_matches)
                if fp in seen_fingerprints:
                    dedup_count += 1
                    if args.verbose:
                        print(
                            f"  DUP:  {log_path.name} lines "
                            f"{start}-{end if end < 10**11 else 'EOF'} "
                            f"({len(session_matches)} matches) — "
                            f"already counted from earlier log"
                        )
                    continue
                seen_fingerprints.add(fp)
                real_shows.append(session_matches)
                source_logs.append(str(log_path))
                if args.verbose:
                    print(
                        f"  REAL SHOW: {log_path.name} "
                        f"lines {start}-{end if end < 10**11 else 'EOF'} "
                        f"({len(session_matches)} matches, "
                        f"runtime={session_matches[-1][0]:.0f}s)"
                    )
            else:
                skip_count += 1
                if args.verbose:
                    head = session_matches[0][1] if session_matches else "-"
                    runtime = session_matches[-1][0] if session_matches else 0
                    print(
                        f"  SKIP: {log_path.name} lines {start}-... "
                        f"({len(session_matches)} matches, "
                        f"runtime={runtime:.0f}s, head_seg={head})"
                    )

    if not real_shows:
        print("ERROR: no real shows detected. Try lowering --min-matches.",
              file=sys.stderr)
        return 1

    pace_table, runtimes = build_pace_table(real_shows)

    # Compute total segment count from script.json if available, else from data
    n_segments_from_data = max(int(k) for k in pace_table.keys()) + 1

    output = {
        "schema_version": 1,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "n_shows": len(real_shows),
        "n_segments": n_segments_from_data,
        "show_runtime_seconds_p10": round(percentile(runtimes, 10), 1),
        "show_runtime_seconds_p50": round(percentile(runtimes, 50), 1),
        "show_runtime_seconds_p90": round(percentile(runtimes, 90), 1),
        "min_matches_threshold": args.min_matches,
        "source_logs": source_logs,
        "pace_table": pace_table,
    }

    args.out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(
        f"Wrote {args.out}: {len(real_shows)} unique shows, "
        f"{len(pace_table)} segments covered, "
        f"runtime p50={output['show_runtime_seconds_p50']:.0f}s "
        f"(p10={output['show_runtime_seconds_p10']:.0f}, "
        f"p90={output['show_runtime_seconds_p90']:.0f}). "
        f"Skipped {skip_count} non-show sessions, "
        f"deduped {dedup_count} duplicate sessions across rolling logs."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
