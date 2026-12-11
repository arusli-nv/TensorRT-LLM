# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-rejoin phase breakdown of the rejoin pause from opt2_rejoin_phases.sbatch runs.

The pause is the authority's committed admission record, ended - began (as data/rejoin_final.csv). It is split
along its critical path (breakdown()): began -> ready (the authority's: every rank stopped at a step boundary and
replied READY) -> INSTALL received -> host exchange installed -> resume iteration reached -> the install phases
(ms; back op excluded, a part of back) -> INSTALLED sent -> ended, following at each collective the rank that
entered it last. Ranks log wall clock (time.time()); the authority and rank 0 share node 0's clock, and each other
node's offset to it is the median gap at which its ranks received the same PROPOSE and INSTALL records
(max_node_clock_offset_ms; it moves only the boundaries where the path changes rank). Untimed time is "other".
The joiner columns hold the joiners' own durations.

usage: opt2_rejoin_phases.py --out data/rejoin_phases.csv <job dir> [<job dir> ...]
"""

import argparse
import csv
import re
import statistics
import sys
from pathlib import Path

TXN = re.compile(
    r"Membership transaction: TransactionSummary\(generation=(\d+), outcome='COMMITTED', removed_ranks=\(\),"
    r".*?added_ranks=\(([\d, ]+)\).*?began_unix_ms=([\d.]+), ready_unix_ms=([\d.]+|None), ended_unix_ms=([\d.]+)"
)
TIMELINE = re.compile(
    r"Rank (\d+) membership generation (\d+) timeline\. Wall clock \(s\): (.*)\. Install phases \(ms\): (.*)$"
)
FIRST = re.compile(r"Rank (\d+) sampled its first step after membership generation (\d+) at wall clock ([\d.]+) s")
CELL = re.compile(r"^(r1|m31)_(none|offline|online)_(crash|node)(?:\.\d+)?$")

# Chart groups, in the failover chart's vocabulary (fig11: kv_remap_s, back_s, load_s, the rest coordination).
KV_CACHE = ("KV cache shrink", "remap", "KV cache resume")
BACKING = ("back",)
COPIES = ("load",)
PLAN = ("plan",)
# Collective steps of the install, where every active rank waits for the last one to enter: the host exchange
# install and the workspace rows check (store groups), the admission epoch (the joiners wait for rank 0's key),
# the request gather (barrier 1) and the plan digest check (allgathers).
BARRIERS = ("host exchange install", "admission epoch", "request gather", "workspace rows check", "digest check")
DETAIL = (
    "stop at step boundary", "install publish", "host exchange install", "run to resume iteration",
    "device sync", "prepare", "admission epoch", "request gather", "release wait", "plan",
    "workspace rows check", "KV cache shrink", "remap", "digest check", "back", "load", "install",
    "KV cache resume", "rearm", "commit",
)


def pairs(text):
    """Parse 'name with spaces 1.5, other 2' into {name: float}."""
    out = {}
    for item in text.split(", "):
        name, _, value = item.rpartition(" ")
        out[name] = float(value)
    return out


def read_logs(gdir):
    txns, timelines, first = {}, {}, {}
    for log in sorted(gdir.glob("server.node*.log")):
        with open(log, "rb") as f:  # binary: line numbers as grep -n counts them (progress bars use \r)
            for n, raw in enumerate(f, 1):
                line = raw.decode(errors="replace")
                if "Membership transaction" in line and (m := TXN.search(line)):
                    g = int(m[1])
                    txns[g] = dict(added=m[2], began=float(m[3]) / 1e3, ended=float(m[5]) / 1e3,
                                   ready=None if m[4] == "None" else float(m[4]) / 1e3, src=f"{log}:{n}")
                elif "timeline. Wall clock" in line and (m := TIMELINE.search(line.rstrip())):
                    timelines.setdefault(int(m[2]), {})[int(m[1])] = (pairs(m[3]), pairs(m[4]), f"{log}:{n}")
                elif "sampled its first step" in line and (m := FIRST.search(line)):
                    first.setdefault(int(m[2]), {})[int(m[1])] = float(m[3])
    return txns, timelines, first


def node_offsets(ranks, gpus_per_node):
    """Per node, its clock minus node 0's: the median gap at which its ranks received the same broadcast records."""
    ref = ranks[0][0]
    diffs = {}
    for r, (marks, _, _) in ranks.items():
        for step in ("propose received", "install received"):
            if step in marks and step in ref:
                diffs.setdefault(r // gpus_per_node, []).append(marks[step] - ref[step])
    return {n: (0.0 if n == 0 else statistics.median(d)) for n, d in diffs.items()}


def segments(marks, phases, off):
    """A rank's install as contiguous (name, start, end) on node 0's clock; 'other' closes any untimed gap."""
    t = marks["install received"] - off
    out = []
    for name, step in (("host exchange install", "host exchange installed"),
                       ("run to resume iteration", "resume iteration reached")):
        out.append((name, t, marks[step] - off))
        t = marks[step] - off
    for name, v in phases.items():
        if name != "back op":
            out.append((name, t, t + v / 1e3))
            t += v / 1e3
    out.append(("other", t, marks["installed sent"] - off))
    return out


def breakdown(txn, ranks, first, skew_ms, joiners, gpus_per_node=4):
    """Split the pause along its critical path, on node 0's clock (the authority's).

    From the commit back: the rank that replied INSTALLED last, through its install phases; at a collective step
    (BARRIERS) the path moves to the rank that entered it last, and the collective's own time counts from that
    entry. Before the first install step: INSTALL publish after the last READY, and the stop at a step boundary.
    """
    began, ready, ended = txn["began"], txn["ready"], txn["ended"]
    need = ("install received", "host exchange installed", "resume iteration reached", "installed sent")
    incomplete = [r for r, (m, _, _) in ranks.items() if any(k not in m for k in need)]
    ranks = {r: v for r, v in ranks.items() if r not in incomplete}
    off = node_offsets(ranks, gpus_per_node)
    segs = {r: segments(m, p, off.get(r // gpus_per_node, 0.0)) for r, (m, p, _) in ranks.items()}
    entry = {}
    for r, ss in segs.items():
        for name, s, _ in ss:
            entry.setdefault(name, {})[r] = s
    cur = max(segs, key=lambda r: segs[r][-1][2])
    ms = {"commit": (ended - segs[cur][-1][2]) * 1e3}
    path = [cur]
    i = len(segs[cur]) - 1
    while i >= 0:
        name, s, e = segs[cur][i]
        last = max(entry[name], key=entry[name].get) if name in BARRIERS else cur
        if last != cur and entry[name][last] > s:
            ms[name] = ms.get(name, 0.0) + (e - entry[name][last]) * 1e3
            cur = last
            path.append(cur)
            i = next(k for k, seg in enumerate(segs[cur]) if seg[0] == name) - 1
            continue
        ms[name] = ms.get(name, 0.0) + (e - s) * 1e3
        i -= 1
    ms["install publish"] = (segs[cur][0][1] - ready) * 1e3
    ms["stop at step boundary"] = (ready - began) * 1e3
    other = ms.pop("other", 0.0)
    total = (ended - began) * 1e3
    negative = [k for k, v in ms.items() if v < -skew_ms]
    unknown = sorted(set(ms) - set(DETAIL))
    src = ranks[path[0]][2]
    # The joining ranks' own durations (one clock each): what rank 0's barrier waits wait for.
    joiner = {}
    for r in joiners:
        if r not in ranks:
            continue
        jm, jp, _ = ranks[r]
        vals = {
            "run to resume iteration": (jm["resume iteration reached"] - jm["host exchange installed"]) * 1e3,
            "device sync + prepare": jp.get("device sync", 0.0) + jp.get("prepare", 0.0),
            "admission epoch": jp.get("admission epoch", 0.0),
            "plan": jp.get("plan", 0.0),
        }
        for k, v in vals.items():
            joiner[k] = max(joiner.get(k, 0.0), v)
    first_step = first.get(0)
    return dict(
        ms=ms, other=other, total=total, negative=negative, unknown=unknown, src=src, joiner=joiner,
        missing_joiners=[r for r in joiners if r not in ranks], path=path, incomplete=incomplete,
        max_offset_ms=round(max(abs(v) for v in off.values()) * 1e3, 2),
        first_step_ms=None if first_step is None else round((first_step - ended) * 1e3, 1),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--skew-ms", type=float, default=2.0)
    ap.add_argument("jobs", nargs="+")
    args = ap.parse_args()
    rows, problems = [], []
    for job in map(Path, args.jobs):
        job_id = job.name.rsplit("-", 1)[-1]
        for cdir in sorted(p for p in job.iterdir() if p.is_dir() and CELL.match(p.name)):
            model, eplb, kind = CELL.match(cdir.name).groups()
            gdir = cdir / f"{model}_{eplb}"
            if not gdir.is_dir():
                problems.append(f"{cdir.name}: no deployment dir")
                continue
            txns, timelines, first = read_logs(gdir)
            idx = 0
            for g in sorted(txns):
                idx += 1
                if g not in timelines:
                    problems.append(f"{cdir.name} gen {g}: no rank timeline")
                    continue
                joiners = [int(r) for r in txns[g]["added"].replace(",", " ").split()]
                if 0 not in timelines[g]:
                    problems.append(f"{cdir.name} gen {g}: no rank 0 timeline")
                    continue
                b = breakdown(txns[g], timelines[g], first.get(g, {}), args.skew_ms, joiners)
                kv = sum(b["ms"].get(k, 0.0) for k in KV_CACHE)
                back = sum(b["ms"].get(k, 0.0) for k in BACKING)
                load = sum(b["ms"].get(k, 0.0) for k in COPIES)
                plan = sum(b["ms"].get(k, 0.0) for k in PLAN)
                coord = sum(v for k, v in b["ms"].items() if k not in KV_CACHE + BACKING + COPIES + PLAN)
                parts = kv + back + load + plan + coord + b["other"]
                row = dict(model=model, eplb=eplb, kind=kind, rejoin_idx=idx, generation=g,
                           added_ranks=" ".join(map(str, joiners)),
                           critical_path_ranks=" ".join(map(str, b["path"])),
                           max_node_clock_offset_ms=b["max_offset_ms"])
                row.update({f"{k.replace(' ', '_')}_ms": round(b["ms"].get(k, 0.0), 1) for k in DETAIL})
                row.update(kv_cache_ms=round(kv, 1), spare_slot_backing_ms=round(back, 1),
                           weight_copies_ms=round(load, 1), plan_placement_ms=round(plan, 1),
                           coordination_ms=round(coord, 1),
                           other_ms=round(b["other"], 1), total_ms=round(b["total"], 1),
                           sum_minus_total_ms=round(parts - b["total"], 3))
                row.update({f"joiner_{k.replace(' + ', '_').replace(' ', '_')}_ms": round(v, 1)
                            for k, v in b["joiner"].items()})
                row.update(first_step_after_commit_ms=b["first_step_ms"], job_id=job_id,
                           log=txns[g]["src"].split("/logs/", 1)[-1],
                           rank0_log=b["src"].split("/logs/", 1)[-1])
                rows.append(row)
                if b["incomplete"]:
                    problems.append(f"{cdir.name} gen {g}: ranks {b['incomplete']} lack timeline steps")
                if abs(parts - b["total"]) > 0.05 * b["total"]:
                    problems.append(f"{cdir.name} gen {g}: phases sum {parts:.1f} ms vs pause {b['total']:.1f} ms")
                if b["missing_joiners"]:
                    problems.append(f"{cdir.name} gen {g}: no timeline from joiners {b['missing_joiners']}")
                if b["negative"]:
                    problems.append(f"{cdir.name} gen {g}: negative segments {b['negative']}")
                if b["unknown"]:
                    problems.append(f"{cdir.name} gen {g}: unmapped phases {b['unknown']}")
                if abs(b["other"]) > 0.05 * b["total"]:
                    problems.append(f"{cdir.name} gen {g}: other {b['other']:.1f} ms > 5% of {b['total']:.1f} ms")
    if not rows:
        sys.exit("no rejoins found: " + "; ".join(problems))
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), restval="")
        w.writeheader()
        w.writerows(rows)
    cells = {}
    for r in rows:
        cells.setdefault((r["model"], r["eplb"], r["kind"]), []).append(r)
    groups = ("kv_cache_ms", "spare_slot_backing_ms", "weight_copies_ms", "plan_placement_ms", "coordination_ms",
              "other_ms")
    print("cell | n | median total ms | median kv / back / load / plan / coord / other ms | dominant step | "
          "first step after commit ms")
    for key, rs in sorted(cells.items()):
        med = {k: statistics.median(r[k] for r in rs) for k in ("total_ms",) + groups}
        detail = {k: statistics.median(r[f"{k.replace(' ', '_')}_ms"] for r in rs) for k in DETAIL}
        dom = max(detail, key=detail.get)
        fs = [r["first_step_after_commit_ms"] for r in rs if r["first_step_after_commit_ms"] is not None]
        print(f"{'_'.join(key)} | {len(rs)} | {med['total_ms']:.0f} | "
              + " / ".join(f"{med[k]:.0f}" for k in groups)
              + f" | {dom} {detail[dom]:.0f} | {statistics.median(fs) if fs else None}")
    print("CHECKS:", "PASS" if not problems else "\n  " + "\n  ".join(problems))


if __name__ == "__main__":
    main()
