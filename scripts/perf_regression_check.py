#!/usr/bin/env python3
"""P2 automatic performance regression check (CLI).

Reads the async performance timeline (runs/perf/timeline.jsonl), compares the recent window
against goal-aligned thresholds and the saved baseline (runs/perf/regression_baseline.json),
prints regressions and exits with code 2 when regressions are detected (0 otherwise).

Usage:
  .venv/bin/python scripts/perf_regression_check.py                 # check
  .venv/bin/python scripts/perf_regression_check.py --write-baseline  # save current window as baseline
  .venv/bin/python scripts/perf_regression_check.py --json --window 100
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from skydive_agent.api.perf_regression import (  # noqa: E402
    default_baseline_path,
    format_regression_report,
    run_regression_check,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeline", default=str(ROOT / "runs" / "perf" / "timeline.jsonl"))
    ap.add_argument("--baseline", default=None, help="baseline JSON (default: regression_baseline.json next to timeline)")
    ap.add_argument("--write-baseline", action="store_true", help="save the current window metrics as the baseline")
    ap.add_argument("--no-baseline", action="store_true", help="ignore baseline, check absolute thresholds only")
    ap.add_argument("--include-untraced", action="store_true",
                    help="also count benchmark/eval events without trace_id/session_id (default: ignore)")
    ap.add_argument("--window", type=int, default=200)
    ap.add_argument("--ratio", type=float, default=1.30)
    ap.add_argument("--json", action="store_true", dest="as_json")
    args = ap.parse_args()

    timeline = Path(args.timeline)
    baseline_path = Path(args.baseline) if args.baseline else default_baseline_path(timeline)
    report = run_regression_check(
        timeline_path_arg=timeline,
        baseline_path=baseline_path,
        use_baseline=not args.no_baseline,
        window=args.window,
        ratio=args.ratio,
        write_baseline_path=baseline_path if args.write_baseline else None,
        runtime_only=not args.include_untraced,
    )
    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_regression_report(report))
    return 2 if report.get("regressions") else 0


if __name__ == "__main__":
    raise SystemExit(main())
