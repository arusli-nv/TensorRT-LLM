#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Summarize one bench_opt_steady_abba run directory (01_main_a, 02_opt_a, 03_opt_b, 04_main_b).

Per load: per-arm median of the 4 runs (2 cases x 2 repeats) for output throughput (sum of the
client parts), wall throughput, median TPOT, p99 TPOT and median TTFT; the paired relative delta
opt/main - 1 (02 vs 01 and 03 vs 04, same repeat index) as mean and Student-t 95% CI (n=4) and its
median; failed requests (num_prompts - completed over every client part); and server error lines
inside the measurement window. Usage: abba_summary.py <run_dir> [--json out.json]
"""

import json
import re
from datetime import datetime
import statistics
import sys
from pathlib import Path

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365}
METRICS = ("output_throughput", "wall_output_throughput", "median_tpot_ms", "p99_tpot_ms",
           "median_ttft_ms")
CASES = ("01_main_a", "02_opt_a", "03_opt_b", "04_main_b")
PAIRS = (("02_opt_a", "01_main_a"), ("03_opt_b", "04_main_b"))
ERR = re.compile(r"Traceback|RankFailureError|\bERROR\b|\[E\]|CUDA error|Exception", re.I)
STAMP = re.compile(r"^\[(\d\d/\d\d/\d{4}-\d\d:\d\d:\d\d)\]")


def ci(vals):
    n = len(vals)
    mean = statistics.mean(vals)
    half = T975[n - 1] * statistics.stdev(vals) / n ** 0.5 if n > 1 else float("nan")
    return mean, half


def failed_requests(case_dir: Path) -> tuple[int, int]:
    prompts = completed = 0
    for f in sorted(case_dir.glob("c*_r*.json")):
        d = json.loads(f.read_text())
        prompts += int(d["num_prompts"])
        completed += int(d["completed"])
    return prompts, completed


def error_lines(case_dir: Path) -> int:
    """Count timestamped server error lines from the warmup's end to the last result.

    Startup retries (the authority is not up yet) and teardown (the job kills the servers) fall
    outside that window.
    """
    results = sorted(case_dir.glob("c*_r*.json"), key=lambda f: f.stat().st_mtime)
    warmup = case_dir / "warmup.json"
    if not results or not warmup.exists():
        return -1
    begin = datetime.fromtimestamp(warmup.stat().st_mtime)
    end = datetime.fromtimestamp(results[-1].stat().st_mtime)
    n = 0
    for f in case_dir.glob("server.*.log"):
        with f.open(errors="replace") as fh:
            for line in fh:
                stamp = STAMP.match(line)
                if stamp and ERR.search(line):
                    t = datetime.strptime(stamp.group(1), "%m/%d/%Y-%H:%M:%S")
                    n += begin <= t <= end
    return n


def main():
    run = Path(sys.argv[1])
    rows = {}
    for case in CASES:
        f = run / case / "summary.json"
        rows[case] = json.loads(f.read_text())["rows"] if f.exists() else None
    out = {"run": str(run), "cases": {}, "loads": {}}
    for case in CASES:
        prompts, completed = failed_requests(run / case)
        out["cases"][case] = {"num_prompts": prompts, "completed": completed,
                              "failed": prompts - completed,
                              "server_error_lines": error_lines(run / case),
                              "present": rows[case] is not None}
    if any(rows[c] is None for c in CASES):
        print(json.dumps(out, indent=1))
        sys.exit("incomplete ABBA: " + ", ".join(c for c in CASES if rows[c] is None))
    for load in sorted({r["per_gpu"] for r in rows["01_main_a"]}):
        by = {c: {r["repeat"]: r for r in rows[c] if r["per_gpu"] == load} for c in CASES}
        res = {}
        for m in METRICS:
            main = [by[c][k][m] for c in ("01_main_a", "04_main_b") for k in sorted(by[c])]
            opt = [by[c][k][m] for c in ("02_opt_a", "03_opt_b") for k in sorted(by[c])]
            deltas = [by[o][k][m] / by[b][k][m] - 1 for o, b in PAIRS for k in sorted(by[o])]
            mean, half = ci(deltas)
            res[m] = {"main_median": statistics.median(main), "opt_median": statistics.median(opt),
                      "main_runs": main, "opt_runs": opt,
                      "pair_deltas_pct": [round(100 * d, 2) for d in deltas],
                      "delta_pct_mean": 100 * mean, "delta_pct_ci95": 100 * half,
                      "delta_pct_median": 100 * statistics.median(deltas), "n": len(deltas)}
        out["loads"][load] = res
    for load, res in out["loads"].items():
        print(f"\n== {load} req/GPU ==")
        for m, r in res.items():
            print(f"  {m:24s} main {r['main_median']:10.2f}  opt {r['opt_median']:10.2f}  "
                  f"delta {r['delta_pct_mean']:+6.2f}% +/- {r['delta_pct_ci95']:.2f} "
                  f"(median {r['delta_pct_median']:+.2f}%, n={r['n']})")
    for case, c in out["cases"].items():
        print(f"  {case}: failed {c['failed']}/{c['num_prompts']}, "
              f"server error lines {c['server_error_lines']}")
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
