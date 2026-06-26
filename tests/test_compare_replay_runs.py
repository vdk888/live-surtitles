"""Unit tests for tools/eval/compare_replay_runs.py (Step 4, 2026-05-11).

Synthetic log files exercise the parser + the regression evaluator end to
end. We don't need real wav-replay traces — the harness operates purely on
log strings, so we craft minimal fixtures.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

# Make tools/eval importable.
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "tools" / "eval"))

import compare_replay_runs as crr  # noqa: E402


# ── Fixtures: synthetic log builders ────────────────────────────────────

def _line(hms: str, msg: str, level: str = "INFO") -> str:
    return f"{hms} [{level}] {msg}\n"


def _baseline_log() -> str:
    """A baseline replay log: 5 matches over ~20s, no T3 fires, no rescue
    failures, no skip>=11. T1 dominates."""
    lines = [
        _line("21:40:00", "Loaded 628 segments from script.json"),
        _line("21:40:01", "MATCH [B] seg=0 conf=0.80 skip=0 [0.2s]: Hello..."),
        _line("21:40:03", "NO MATCH [0.2s] (streak=1): noise"),
        _line("21:40:05", "MATCH [B] seg=1 conf=0.76 skip=0 [0.2s]: World..."),
        _line("21:40:07", "NO MATCH [0.2s] (streak=1): noise"),
        _line("21:40:09", "NO MATCH [0.2s] (streak=2): noise"),
        _line("21:40:11", "MATCH [B] seg=2 conf=0.55 skip=0 [0.2s]: Three..."),
        _line("21:40:13", "MATCH [B2-semantic] seg=4 sim=0.72 [0.2s]: Four..."),
        _line("21:40:20", "MATCH [B] seg=5 conf=0.60 skip=0 [0.2s]: Five..."),
    ]
    return "".join(lines)


def _candidate_log_clean() -> str:
    """Candidate: same shape, slightly fewer no-matches, an extra T2 fire.
    Should PASS all regression rules."""
    lines = [
        _line("21:50:00", "Loaded 628 segments from script.json"),
        _line("21:50:01", "MATCH [parallel] seg=0 fused=0.80 skip=0 STRONG [0.2s]: Hello..."),
        _line("21:50:03", "MATCH [parallel] seg=1 fused=0.76 skip=0 STRONG [0.2s]: World..."),
        _line("21:50:05", "NO MATCH [parallel] [0.2s] (streak=1): noise"),
        _line("21:50:07", "MATCH [parallel] seg=2 fused=0.55 skip=0 weak (no re-anchor) [0.2s]: Three..."),
        _line("21:50:09", "MATCH [B2-semantic] seg=3 sim=0.72 [0.2s]: Three-and-a-half..."),
        _line("21:50:11", "MATCH [B2-semantic] seg=4 sim=0.71 [0.2s]: Four..."),
        _line("21:50:18", "MATCH [parallel] seg=5 fused=0.60 skip=0 STRONG [0.2s]: Five..."),
    ]
    return "".join(lines)


def _candidate_log_regressed() -> str:
    """Candidate that VIOLATES regression rules: introduces RESCUE_FAILED,
    has a skip>=11 jump, low match rate."""
    lines = [
        _line("22:00:00", "Loaded 628 segments from script.json"),
        _line("22:00:01", "MATCH [B] seg=0 conf=0.80 skip=0 [0.2s]: Hello..."),
        _line("22:00:05", "NO MATCH [0.2s] (streak=1): noise"),
        _line("22:00:07", "NO MATCH [0.2s] (streak=2): noise"),
        _line("22:00:09", "NO MATCH [0.2s] (streak=3): noise"),
        _line("22:00:11", "NO MATCH [0.2s] (streak=4): noise"),
        _line("22:00:13", "NO MATCH [0.2s] (streak=5): noise"),
        _line("22:00:15", "NO MATCH [0.2s] (streak=6): noise"),
        _line("22:00:17", "NO MATCH [0.2s] (streak=7): noise"),
        _line("22:00:19", "NO MATCH [0.2s] (streak=8): noise"),
        _line("22:00:21", "RESCUE_FAILED: cascade=25 expected_seg=12 range=[10,30) source=live conf=0.40"),
        _line("22:00:23", "MATCH [B3-rescue] seg=12 sim=0.61 skip=11 [0.2s]: Eleven jump..."),
        _line("22:00:25", "ERROR Something broke", level="ERROR"),
    ]
    return "".join(lines)


# ── Tests: parser ──────────────────────────────────────────────────────

class TestParser:
    def test_parses_all_tier_match_lines(self, tmp_path: Path):
        p = tmp_path / "log.txt"
        p.write_text(
            _line("12:00:00", "MATCH [B] seg=10 conf=0.80 skip=0")
            + _line("12:00:01", "MATCH [B2-semantic] seg=11 sim=0.72")
            + _line("12:00:02", "MATCH [B3-rescue] seg=20 sim=0.61 skip=9")
            + _line("12:00:03", "MATCH [parallel] seg=21 fused=0.55 skip=1 STRONG")
        )
        stats = crr.parse_log(p, label="t")
        assert stats.tier_counts() == {"T1": 1, "T2": 1, "T3": 1, "parallel": 1}
        # Spot-check seg/conf parsing for each tier
        by_tier = {m.tier: m for m in stats.matches}
        assert by_tier["T1"].seg == 10 and by_tier["T1"].conf == 0.80
        assert by_tier["T2"].seg == 11 and by_tier["T2"].conf == 0.72
        assert by_tier["T3"].seg == 20 and by_tier["T3"].conf == 0.61
        assert by_tier["parallel"].seg == 21 and by_tier["parallel"].conf == 0.55

    def test_counts_no_matches_and_errors(self, tmp_path: Path):
        p = tmp_path / "log.txt"
        p.write_text(
            _line("12:00:00", "NO MATCH [0.1s] (streak=1): blah")
            + _line("12:00:01", "NO MATCH [0.1s] (streak=2): blah")
            + _line("12:00:02", "boom", level="ERROR")
            + _line("12:00:03", "RESCUE_FAILED: cascade=25 expected_seg=0 range=[0,1) source=live conf=0.4")
        )
        stats = crr.parse_log(p, label="t")
        assert stats.no_match_count == 2
        # error_count tracks only lines logged at level=ERROR. RESCUE_FAILED
        # is logged at INFO in production, counted separately below.
        assert stats.error_count == 1
        assert stats.rescue_failed_count == 1

    def test_handles_missing_file(self, tmp_path: Path):
        p = tmp_path / "does-not-exist.log"
        stats = crr.parse_log(p, label="empty")
        assert stats.total_matches() == 0
        assert stats.no_match_count == 0

    def test_handles_midnight_wrap(self, tmp_path: Path):
        # Two matches straddling midnight; the second must have a LATER ts_s
        # than the first despite a lower HH:MM:SS.
        p = tmp_path / "log.txt"
        p.write_text(
            _line("23:59:55", "MATCH [B] seg=0 conf=0.80 skip=0")
            + _line("00:00:05", "MATCH [B] seg=1 conf=0.80 skip=1")
        )
        stats = crr.parse_log(p, label="wrap")
        assert stats.matches[0].ts_s < stats.matches[1].ts_s
        assert (stats.matches[1].ts_s - stats.matches[0].ts_s) == pytest.approx(10.0)


# ── Tests: derived stats ───────────────────────────────────────────────

class TestDerivedStats:
    def test_skip_distribution_from_seg_deltas(self, tmp_path: Path):
        p = tmp_path / "log.txt"
        p.write_text(
            _line("12:00:00", "MATCH [B] seg=0 conf=0.80 skip=0")
            + _line("12:00:02", "MATCH [B] seg=5 conf=0.70 skip=4")     # +5: counts for >=4
            + _line("12:00:04", "MATCH [B] seg=15 conf=0.65 skip=9")    # +10: counts for >=4, >=10
            + _line("12:00:06", "MATCH [B] seg=27 conf=0.65 skip=11")   # +12: counts for >=4, >=10, >=11
        )
        stats = crr.parse_log(p, label="t")
        sd = stats.skip_distribution()
        assert sd["skip_>=4"] == 3
        assert sd["skip_>=10"] == 2
        assert sd["skip_>=11"] == 1

    def test_gap_buckets_and_worst_gaps(self, tmp_path: Path):
        p = tmp_path / "log.txt"
        # Gaps: 1s, 5s, 60s
        p.write_text(
            _line("12:00:00", "MATCH [B] seg=0 conf=0.80 skip=0")
            + _line("12:00:01", "MATCH [B] seg=1 conf=0.80 skip=0")    # 1s gap
            + _line("12:00:06", "MATCH [B] seg=2 conf=0.80 skip=0")    # 5s gap
            + _line("12:01:06", "MATCH [B] seg=3 conf=0.80 skip=0")    # 60s gap
        )
        stats = crr.parse_log(p, label="t")
        buckets = stats.gap_buckets()
        # Bucket boundaries are [lo, hi): 1s -> "1-2s", 5s -> "5-10s", 60s -> ">=300s"? No, "60-300s"
        assert buckets["1-2s"] == 1
        assert buckets["5-10s"] == 1
        assert buckets["60-300s"] == 1
        # Worst gap is 60s
        worst = stats.worst_gaps(1)
        assert worst[0]["gap_s"] == 60.0
        assert worst[0]["from_seg"] == 2 and worst[0]["to_seg"] == 3

    def test_match_rate_pct(self, tmp_path: Path):
        p = tmp_path / "log.txt"
        # 3 matches + 1 no-match = 75%
        p.write_text(
            _line("12:00:00", "MATCH [B] seg=0 conf=0.80 skip=0")
            + _line("12:00:01", "MATCH [B] seg=1 conf=0.80 skip=0")
            + _line("12:00:02", "MATCH [B] seg=2 conf=0.80 skip=0")
            + _line("12:00:03", "NO MATCH [0.1s] (streak=1): x")
        )
        stats = crr.parse_log(p, label="t")
        assert stats.match_rate_pct() == pytest.approx(75.0)

    def test_long_gap_count(self, tmp_path: Path):
        p = tmp_path / "log.txt"
        p.write_text(
            _line("12:00:00", "MATCH [B] seg=0 conf=0.80 skip=0")
            + _line("12:00:25", "MATCH [B] seg=1 conf=0.80 skip=0")   # 25s gap
            + _line("12:01:00", "MATCH [B] seg=2 conf=0.80 skip=0")   # 35s gap -> long
        )
        stats = crr.parse_log(p, label="t")
        assert stats.long_gap_count(30.0) == 1


# ── Tests: regression evaluator ────────────────────────────────────────

class TestRegressions:
    def test_clean_candidate_passes_all_blocking_rules(self, tmp_path: Path):
        log_a = tmp_path / "a.log"
        log_b = tmp_path / "b.log"
        log_a.write_text(_baseline_log())
        log_b.write_text(_candidate_log_clean())
        report, _, _, regs = crr.build_report(
            "baseline", log_a, "parallel_on", log_b)
        assert report["overall_regression_status"] == "PASS"
        # All blocking rules PASS
        by_name = {r["name"]: r for r in report["regressions"]}
        assert by_name["skip_>=11_zero"]["status"] == "PASS"
        assert by_name["rescue_failed_not_introduced"]["status"] == "PASS"
        assert by_name["match_rate_floor_22pct"]["status"] == "PASS"
        assert by_name["worst_gap_under_250s"]["status"] == "PASS"
        # T2 fire count INFO row reflects the bump
        assert by_name["t2_fire_count"]["status"] == "INFO"
        assert by_name["t2_fire_count"]["b_value"] > by_name["t2_fire_count"]["a_value"]

    def test_regressed_candidate_fails_blocking_rules(self, tmp_path: Path):
        log_a = tmp_path / "a.log"
        log_b = tmp_path / "b.log"
        log_a.write_text(_baseline_log())
        log_b.write_text(_candidate_log_regressed())
        report, _, _, _ = crr.build_report(
            "baseline", log_a, "broken", log_b)
        assert report["overall_regression_status"] == "FAIL"
        by_name = {r["name"]: r for r in report["regressions"]}
        # skip>=11 introduced -> FAIL
        assert by_name["skip_>=11_zero"]["status"] == "FAIL"
        # RESCUE_FAILED introduced (A had 0, B has 1) -> FAIL
        assert by_name["rescue_failed_not_introduced"]["status"] == "FAIL"

    def test_exit_code_zero_on_pass_nonzero_on_fail(self, tmp_path: Path, capsys):
        log_a = tmp_path / "a.log"
        log_b_ok = tmp_path / "b_ok.log"
        log_b_bad = tmp_path / "b_bad.log"
        log_a.write_text(_baseline_log())
        log_b_ok.write_text(_candidate_log_clean())
        log_b_bad.write_text(_candidate_log_regressed())

        code = crr.main([
            "--label-a", "baseline", "--log-a", str(log_a),
            "--label-b", "candidate", "--log-b", str(log_b_ok),
            "--quiet",
        ])
        assert code == 0

        code = crr.main([
            "--label-a", "baseline", "--log-a", str(log_a),
            "--label-b", "candidate", "--log-b", str(log_b_bad),
            "--quiet",
        ])
        assert code == 1


# ── Tests: JSON output ──────────────────────────────────────────────────

class TestJsonOutput:
    def test_json_report_has_expected_schema(self, tmp_path: Path):
        log_a = tmp_path / "a.log"
        log_b = tmp_path / "b.log"
        out = tmp_path / "out.json"
        log_a.write_text(_baseline_log())
        log_b.write_text(_candidate_log_clean())
        code = crr.main([
            "--label-a", "baseline", "--log-a", str(log_a),
            "--label-b", "parallel_on", "--log-b", str(log_b),
            "--output-json", str(out),
            "--quiet",
        ])
        assert code == 0
        data = json.loads(out.read_text())
        assert data["schema"] == "compare_replay_runs_v1"
        for side in ("a", "b"):
            assert "tier_counts" in data[side]
            assert set(data[side]["tier_counts"].keys()) == {"T1", "T2", "T3", "parallel"}
            assert "gap_buckets" in data[side]
            assert "worst_gaps_top10" in data[side]
            assert "skip_distribution" in data[side]
        assert isinstance(data["regressions"], list) and len(data["regressions"]) >= 4
        assert data["overall_regression_status"] in ("PASS", "FAIL")


# ── Tests: render_diff doesn't crash on empty/edge inputs ──────────────

class TestRender:
    def test_render_diff_with_empty_runs(self, tmp_path: Path):
        # Both logs empty — render should still produce some output
        log_a = tmp_path / "a.log"
        log_b = tmp_path / "b.log"
        log_a.write_text("")
        log_b.write_text("")
        report, a, b, regs = crr.build_report("A", log_a, "B", log_b)
        text = crr.render_diff(a, b, regs)
        assert "Replay comparison" in text
        assert "Tier counts" in text
        assert "Regression rules" in text
