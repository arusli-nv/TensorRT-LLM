#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-survivor restore phases of failover matrix runs, one CSV row per survivor and failure (benchmark-only).

Usage: python3 opt2_survivor_phases.py OUT.csv <run>/<model>_<eplb> ...
Each directory holds a matrix deployment's summary.json and server*.log (opt2_failover_matrix.sbatch). Each failure's
degraded generation (summary.json `gen_degraded`) selects the "restored membership generation" lines of that
generation, parsed with the driver's own patterns.
"""

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from opt2_failover_driver import PHASE_RE, RESTORE_RE  # noqa: E402

PHASES = ("prepare", "request gather", "KV cache shrink", "remap", "back", "back op", "load", "install", "rearm")


def survivors(group_dir):
    """{generation: {rank: (total ms, experts loaded, {phase: ms})}} from the server logs of one deployment."""
    by_gen = {}
    for p in sorted(group_dir.glob("server*.log")):
        for m in RESTORE_RE.finditer(p.read_bytes().decode(errors="replace")):
            phases = {pm.group(1).strip(): float(pm.group(2)) for pm in PHASE_RE.finditer(m.group(7))}
            by_gen.setdefault(int(m.group(2)), {})[int(m.group(1))] = (float(m.group(3)), int(m.group(4)), phases)
    return by_gen


def main():
    out, dirs = Path(sys.argv[1]), [Path(d) for d in sys.argv[2:]]
    header = ["model", "eplb", "kind", "kill", "victim_ranks", "generation", "rank", "node", "total_ms",
              "experts_loaded", *[p.replace(" ", "_") + "_ms" for p in PHASES], "job_id"]
    rows = 0
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for d in dirs:
            model, eplb = d.name.split("_", 1)
            job = d.parent.name.rsplit("-", 1)[1]
            by_gen = survivors(d)
            for kind, cell in json.loads((d / "summary.json").read_text())["cells"].items():
                for c in cell["cycles"]:
                    gen = c.get("gen_degraded")
                    for rank, (total, experts, phases) in sorted(by_gen.get(gen, {}).items()):
                        w.writerow([model, eplb, kind, c["kill"], " ".join(map(str, c["victim_ranks"])), gen, rank,
                                    rank // 4, total, experts, *[phases.get(p) for p in PHASES], job])
                        rows += 1
    print(f"{rows} survivor rows -> {out}")


if __name__ == "__main__":
    main()
