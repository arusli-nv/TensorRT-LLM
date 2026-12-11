#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The failed-ranks sweep CSV (REQ-19) from k<N> matrix deployments (benchmark-only).

Usage: python3 opt2_ksweep_csv.py OUT.csv <run>/<model>_<eplb> ...

One row per model, EPLB mode and k (medians over the k's cycles across the given deployments), plus k = 0: the
healthy windows of all cycles. Throughput is Little's law over each window (opt2_littles_law.py); latencies are the
driver's per-cycle readout.
"""

import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from opt2_littles_law import cycle_rates  # noqa: E402

HEADER = ["model", "total_gpus", "mode", "failed_ranks", "surviving_gpus", "kill_to_commit_s", "kill_to_first_token_s",
          "client_gap_s", "healthy_tok_s", "degraded_tok_s", "degraded_pct", "failed_reqs", "total_reqs", "n_cycles",
          "job_id"]
MODELS = {"r1": "DeepSeek-R1", "m31": "MiniMax-M3.1-Flash"}


def med(values):
    values = [v for v in values if v is not None]
    return round(statistics.median(values), 3) if values else None


def main():
    out, dirs, world = Path(sys.argv[1]), [Path(d) for d in sys.argv[2:]], 16
    groups = {}  # (model, mode) -> {k: [(cycle, healthy, degraded, job)]}, over every deployment of that pair
    for d in dirs:
        model, mode = d.name.split("_", 1)
        job = d.parent.name.rsplit("-", 1)[1]
        for kind, c, h, _, g, _ in cycle_rates(d):
            if kind.startswith("k") and "error" not in c:
                groups.setdefault((model, mode), {}).setdefault(int(kind[1:]), []).append((c, h, g, job))
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for (model, mode), by_k in groups.items():
            every = [x for cycles in by_k.values() for x in cycles]
            h0 = med([x[1] for x in every])
            w.writerow([MODELS[model], world, mode, 0, world, None, None, None, h0, h0, 100.0, None, None,
                        len(every), "+".join(sorted({x[3] for x in every}))])
            for k, cycles in sorted(by_k.items()):
                h, g = med([x[1] for x in cycles]), med([x[2] for x in cycles])
                job = "+".join(sorted({x[3] for x in cycles}))
                w.writerow([MODELS[model], world, mode, k, world - k,
                            med([x[0].get("kill_to_commit_s") for x in cycles]),
                            med([x[0].get("kill_to_first_token_s") for x in cycles]),
                            med([x[0].get("outage_s") for x in cycles]), h, g,
                            round(100 * g / h, 1) if h and g else None,
                            sum(x[0].get("failed", 0) for x in cycles), sum(x[0].get("total", 0) for x in cycles),
                            len(cycles), job])
    print(out.read_text())


if __name__ == "__main__":
    main()
