#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Summarize one bench_opt_steady_3arm run directory (cases NN_<arm>_<name>, arms A, B and C).

Per load: per-arm median over its runs of each metric, and the paired relative deltas B/A, C/A and
C/B - 1 (runs of the same block of three cases, A B C or C B A) as mean, Student-t 95% CI and
median; failed requests and server error lines per case, counted as abba_summary.py counts them.
Usage: steady_3arm_summary.py <run_dir> [--json out.json]
"""

import json
import statistics
import sys
from pathlib import Path

from abba_summary import METRICS, ci, error_lines, failed_requests

PAIRS = (("B", "A"), ("C", "A"), ("C", "B"))


def main():
    run = Path(sys.argv[1])
    out = {"run": str(run), "cases": {}, "loads": {}}
    runs = {}  # load -> arm -> (block, repeat) -> driver row
    cases = sorted(p for p in run.iterdir() if p.is_dir() and p.name[:2].isdigit())
    # A block holds each arm once: three cases with arms A, B and C, two with A and C only.
    block_size = len({case.name.split("_")[1] for case in cases})
    for case in cases:
        prompts, completed = failed_requests(case)
        summary = case / "summary.json"
        out["cases"][case.name] = {"num_prompts": prompts, "completed": completed,
                                   "failed": prompts - completed,
                                   "server_error_lines": error_lines(case),
                                   "present": summary.exists()}
        if not summary.exists():
            continue
        block, arm = (int(case.name[:2]) - 1) // block_size, case.name.split("_")[1]
        for row in json.loads(summary.read_text())["rows"]:
            runs.setdefault(row["per_gpu"], {}).setdefault(arm, {})[block, row["repeat"]] = row
    for load, arms in sorted(runs.items()):
        res = out["loads"][load] = {}
        for m in METRICS:
            res[m] = {arm: {"median": statistics.median(r[m] for r in by.values()),
                            "runs": [by[k][m] for k in sorted(by)]}
                      for arm, by in sorted(arms.items())}
            for x, y in PAIRS:
                keys = sorted(set(arms.get(x, {})) & set(arms.get(y, {})))
                if not keys:
                    continue
                deltas = [arms[x][k][m] / arms[y][k][m] - 1 for k in keys]
                mean, half = ci(deltas)
                res[m][f"{x}/{y}"] = {"pair_deltas_pct": [round(100 * d, 2) for d in deltas],
                                      "delta_pct_mean": 100 * mean, "delta_pct_ci95": 100 * half,
                                      "delta_pct_median": 100 * statistics.median(deltas),
                                      "n": len(deltas)}
    for load, res in out["loads"].items():
        print(f"\n== {load} req/GPU ==")
        for m, r in res.items():
            medians = "  ".join(f"{a} {r[a]['median']:10.2f}" for a in "ABC" if a in r)
            deltas = "  ".join(
                f"{p} {r[p]['delta_pct_mean']:+6.2f}% +/- {r[p]['delta_pct_ci95']:.2f} (n={r[p]['n']})"
                for p in (f"{x}/{y}" for x, y in PAIRS) if p in r)
            print(f"  {m:24s} {medians}  {deltas}")
    for case, c in out["cases"].items():
        print(f"  {case}: failed {c['failed']}/{c['num_prompts']}, "
              f"server error lines {c['server_error_lines']}")
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
