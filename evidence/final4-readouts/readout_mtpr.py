#!/usr/bin/env python3
"""MTPR readout (logs/final4/README.md, section MTPR). Benchmark-only, never part of TensorRT-LLM.

    /usr/bin/python3 -B readout_mtpr.py logs/pack-MTPR-<JOB>

Per valid shard (verdicts.txt "VERDICT shard=R1.MTPR.none.<k> VALID" and validity-client_cpu_procs.txt ending PASS) the
arms ran M F F M: pair 1 = cases 01 (main) and 02 (FT), pair 2 = cases 04 (main) and 03 (FT). Per pair and load
(l32, l128) the ratio 100 x (FT - main) / main of the merged result's mean avg_decoded_tokens_per_iter (the acceptance
length; the merged result's weighted mean, never its min or max) and of output_throughput (tok/s); also reported:
median TPOT. Per load: the mean over pairs and its 95% Student t interval. No pass or fail.
"""
import json
import math
import re
import sys
from pathlib import Path

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
METRICS = (("AL", "mean_avg_decoded_tokens_per_iter"), ("tok/s", "output_throughput"), ("TPOT_p50", "median_tpot_ms"))
LOADS = ("l32", "l128")


def result(case, load):
    d = json.loads((case / "bench" / f"before.0-{load}.json").read_text())
    assert d.get("completed") == d.get("num_prompts") and not any(d.get("errors") or []), (case, load, d.get("completed"))
    assert d.get("mean_avg_decoded_tokens_per_iter"), (case, load, "no acceptance length")
    return d


def cases(shard):
    found = {int(p.name[:2]): p for p in sorted((shard / "g0").glob("0?-none-*"))}
    assert sorted(found) == [1, 2, 3, 4], (shard, sorted(found))
    for i, arm in ((1, "main"), (2, "ft"), (3, "ft"), (4, "main")):
        assert f"-none-{arm}-" in found[i].name, found[i].name
    return found


def valid(run, shard, skip):
    sid = f"R1.MTPR.none.{shard.name[1:]}"
    if skip:
        return True
    verdicts = (run / "verdicts.txt").read_text().splitlines() if (run / "verdicts.txt").is_file() else []
    cpu = shard / "validity-client_cpu_procs.txt"
    ok_cpu = cpu.is_file() and cpu.read_text().split() and cpu.read_text().split()[-1] == "PASS"
    return f"VERDICT shard={sid} VALID" in verdicts and ok_cpu


def ci(xs):
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, float("nan"), float("nan")
    h = T975[n - 1] * math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) / math.sqrt(n)
    return m, m - h, m + h


def main(run, skip=False):
    rows = {(load, name): [] for load in LOADS for name, _ in METRICS}
    used = []
    for shard in sorted(run.glob("s[0-9]*")):
        if not valid(run, shard, skip):
            print(f"MTPR_SHARD {shard.name} INVALID: no claim from it")
            continue
        c = cases(shard)
        used.append(shard.name)
        for k, (m, f) in enumerate(((1, 2), (4, 3)), 1):
            for load in LOADS:
                rm, rf = result(c[m], load), result(c[f], load)
                out = [f"MTPR_PAIR {shard.name} pair={k} load={load}"]
                for name, key in METRICS:
                    ratio = 100 * (rf[key] - rm[key]) / rm[key]
                    rows[(load, name)].append(ratio)
                    out.append(f"{name} main={rm[key]:.4f} FT={rf[key]:.4f} {ratio:+.3f}%")
                print(" ".join(out))
    for load in LOADS:
        parts = []
        for name, _ in METRICS:
            m, lo, hi = ci(rows[(load, name)]) if rows[(load, name)] else (float("nan"),) * 3
            parts.append(f"{name} {m:+.3f}% [{lo:+.3f}, {hi:+.3f}]")
        n = len(rows[(load, "AL")])
        print(f"MTPR_PAIRED load={load} FT vs main, per pair 100 x (FT - main) / main, mean [95% t CI] n={n} pairs "
              f"from shards {used}: " + "; ".join(parts) + " (reported, not judged)")
    if len(used) < 2:
        print(f"MTPR_RESULT incomplete: {len(used)} valid shard(s) of 2")


if __name__ == "__main__":
    argv = [a for a in sys.argv[1:] if a != "--skip-validity"]
    assert len(argv) == 1 and re.search(r"\S", argv[0]), __doc__
    main(Path(argv[0]), "--skip-validity" in sys.argv)
