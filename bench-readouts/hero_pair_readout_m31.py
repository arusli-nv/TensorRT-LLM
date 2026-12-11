#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-M3.1-Flash variant of hero_pair_readout.py: both arms' output tok/s in 10 s bins through the kill,
from one hero_paired_m31.sbatch job.

Usage: python3 hero_pair_readout_m31.py JOB OUT_PREFIX

Writes OUT_PREFIX.csv (one row per arm and bin) and OUT_PREFIX_events.csv (crashes, first tokens, rejoins, restart),
both with times relative to each arm's kill of the victim rank, and prints the numbers the prose quotes.
Bins start at each arm's first send, as hero_default_restart_readout.py: tokens count at each streamed chunk's
arrival, an ok request's chunk carrying its completion tokens / chunks and a failed request's chunk (a failed stream
has no usage) the mean of the ok chunks in its bin. The fault-tolerant arm's fault times come from
logs/readout-m31-JOB.csv (tools/readout_failover.py m31-JOB); its first fault is the kill both arms share. A run with
a single fault has no next fault. When the default arm's load ends before the relaunched server serves, its first
token after the restart is not in the client rows; the restart's first answer (restart.json) is then its end of
downtime.
"""

import bisect
import csv
import json
import os
import re
import statistics
import sys

LOGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs")
BIN_S = 10.0
T_LO_MIN, T_HI_MIN = -1.5, 8.5
BASELINE_FROM_S = 60.0


def load_rows(path):
    rows = []
    with open(path) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


def bins(rows, kill):
    first = min(r["start"] for r in rows)
    chunks = []
    for r in rows:
        ct = r.get("ct") or ()
        per = r["tok"] / len(ct) if ct and r.get("ok") and r.get("tok") else None
        chunks.extend((r["start"] + c / 1e3, per) for c in ct)
    n = int((max(t for t, _ in chunks) - first) // BIN_S) + 1
    ok_tok, ok_n, failed_n = [0.0] * n, [0] * n, [0] * n
    for t, per in chunks:
        i = int((t - first) // BIN_S)
        if per is None:
            failed_n[i] += 1
        else:
            ok_tok[i] += per
            ok_n[i] += 1
    tok_s = []
    for i in range(n):
        assert ok_n[i] or not failed_n[i], ("a bin holds only failed chunks", i)
        tok_s.append((ok_tok[i] + (failed_n[i] * ok_tok[i] / ok_n[i] if failed_n[i] else 0.0)) / BIN_S)
    arrivals, failed = [0] * n, [0] * n
    for r in rows:
        i = int((r["start"] - first) // BIN_S)
        if i < n:
            arrivals[i] += 1
            failed[i] += not r.get("ok")
    starts = sorted(r["start"] for r in rows)
    ends = sorted(r.get("end", float("inf")) for r in rows)
    out = []
    for i in range(n):
        t_end = first + (i + 1) * BIN_S
        out.append(dict(bin_start_s=i * BIN_S, t_min=(first + i * BIN_S + BIN_S / 2 - kill) / 60.0, tok_s=tok_s[i],
                        arrivals=arrivals[i], in_flight=bisect.bisect_left(starts, t_end) - bisect.bisect_right(ends, t_end),
                        failed_by_arrival=failed[i]))
    return first, out, sorted(t for t, _ in chunks)


def main():
    job, prefix = sys.argv[1], sys.argv[2]
    ft_dir = os.path.join(LOGS, f"opt2-openloop-m31-{job}")
    df_dir = os.path.join(LOGS, f"hero-default-restart-m31-{job}", "measured")
    readout = f"readout-m31-{job}.csv"
    with open(os.path.join(LOGS, readout)) as f:
        faults = sorted((dict(r, line=n + 2) for n, r in enumerate(csv.DictReader(f))),
                        key=lambda r: float(r["kill_unix"]))
    kill = float(faults[0]["kill_unix"])
    with open(os.path.join(df_dir, "kill.txt")) as f:
        df_kill = next(float(line) for line in f if re.fullmatch(r"\d+\.\d+", line.strip()))
    with open(os.path.join(df_dir, "restart.json")) as f:
        restart = json.load(f)
    with open(os.path.join(ft_dir, "summary.json")) as f:
        rate = json.load(f)["rate_req_s"]
    with open(os.path.join(LOGS, f"hero-paired-m31-{job}.out")) as f:
        nodes = next(m.group(1) for line in f if (m := re.search(r"openloop-m31\] nodes=(\S+(?: \S+)*) node0=", line)))

    events = []
    next_fault_min = None
    for r in faults:
        t = float(r["kill_unix"]) - kill
        if t / 60.0 > T_HI_MIN:
            events.append(("fault_tolerant", "next_fault", t, f"{r['kind']} of rank {r['victim_ranks']}", r["line"]))
            next_fault_min = t / 60.0
            break
        assert r["kind"] == "crash", ("only crashes fall inside the window", r["kind"])
        events.append(("fault_tolerant", "crash", t, f"SIGKILL of rank {r['victim_ranks']}", r["line"]))
        events.append(("fault_tolerant", "first_token", t + float(r["kill_to_first_token_s"]),
                       "first chunk after the failover commits", r["line"]))
        events.append(("fault_tolerant", "rejoin", t + float(r["kill_to_commit_s"]) + float(r["commit_to_rejoin_s"]),
                       f"rank {r['victim_ranks']} rejoin transaction begins", r["line"]))
    crashes_in_window = sum(1 for e in events if e[1] == "crash")

    summary = {}
    series = {}
    for arm, path, k in (("fault_tolerant", os.path.join(ft_dir, "openloop.rows.jsonl"), kill),
                         ("default", os.path.join(df_dir, "rows.0.jsonl"), df_kill)):
        rows = load_rows(path)
        first, b, chunk_t = bins(rows, k)
        series[arm] = [x for x in b if T_LO_MIN <= x["t_min"] <= T_HI_MIN]
        kill_rel = k - first
        base = [x["tok_s"] for x in b if x["bin_start_s"] >= BASELINE_FROM_S and x["bin_start_s"] + BIN_S <= kill_rel]
        sent_base = [x["arrivals"] for x in b if x["bin_start_s"] >= BASELINE_FROM_S and x["bin_start_s"] + BIN_S <= kill_rel]
        w0, w1 = k + T_LO_MIN * 60.0, k + T_HI_MIN * 60.0
        window = [r for r in rows if w0 <= r["start"] < w1]
        at_kill = [r for r in rows if r["start"] < k < r.get("end", float("inf"))]
        summary[arm] = dict(first_send=round(first, 3), kill_rel_first_send_s=round(kill_rel, 3), requests=len(rows),
                            failed=sum(1 for r in rows if not r.get("ok")),
                            last_send_rel_kill_s=round(max(r["start"] for r in rows) - k, 3),
                            baseline_tok_s_mean=round(statistics.mean(base), 1), baseline_bins=len(base),
                            baseline_req_s=round(sum(sent_base) / (BIN_S * len(sent_base)), 2),
                            in_flight_at_kill=len(at_kill), failed_in_flight_at_kill=sum(1 for r in at_kill if not r.get("ok")),
                            window_requests=len(window), window_failed=sum(1 for r in window if not r.get("ok")))
        if arm == "fault_tolerant":
            f0 = faults[0]
            summary[arm].update(kill_to_commit_s=float(f0["kill_to_commit_s"]),
                                kill_to_first_token_s=float(f0["kill_to_first_token_s"]),
                                commit_to_rejoin_s=float(f0["commit_to_rejoin_s"]),
                                kill_to_rejoin_s=round(float(f0["kill_to_commit_s"]) + float(f0["commit_to_rejoin_s"]), 3))
        if arm == "default":
            free = float(restart["gpus_free"])
            i = bisect.bisect_right(chunk_t, free)
            first_token = chunk_t[i] if i < len(chunk_t) else None
            end_down = first_token if first_token is not None else float(restart["first_answer"])
            sent_down = [r for r in rows if k <= r["start"] < end_down]
            after = [r for r in rows if r["start"] >= end_down]
            summary[arm].update(kill_to_gpus_free_s=round(free - k, 3),
                                kill_to_ready_s=round(float(restart["ready"]) - k, 3),
                                kill_to_first_answer_s=round(float(restart["first_answer"]) - k, 3),
                                kill_to_first_token_s=None if first_token is None else round(first_token - k, 3),
                                downtime_end="first_token" if first_token is not None else "restart first_answer",
                                sent_before_first_token=len(sent_down),
                                failed_sent_before_first_token=sum(1 for r in sent_down if not r.get("ok")),
                                sent_after_first_token=len(after), failed_after_first_token=sum(1 for r in after if not r.get("ok")))
            events += [("default", "crash", 0.0, f"SIGKILL of rank {restart['victim']}, then a full restart", "kill.txt"),
                       ("default", "gpus_free", free - k, "the killed deployment's GPUs are free", "restart.json gpus_free"),
                       ("default", "ready", float(restart["ready"]) - k, "the relaunched server is ready", "restart.json ready"),
                       ("default", "first_answer", float(restart["first_answer"]) - k,
                        "the relaunched server answers a probe request", "restart.json first_answer")]
            if first_token is not None:
                events.append(("default", "first_token", first_token - k, "first chunk after the GPUs are free",
                               "rows.0.jsonl"))

    if next_fault_min is None:
        later = "The run has no later fault."
    else:
        later = f"Its next fault comes at {next_fault_min:+.2f} min."
    with open(prefix + ".csv", "w") as f:
        f.write(f"# The hero comparison from job {job} (tools/hero_paired_m31.sbatch), both arms on the same 4 GB200 nodes "
                f"{nodes}: MiniMax-M3.1-Flash DEP16 with DSpark, no load balancer, Poisson {rate} req/s from\n"
                "# one client process (seed 7), ISL 1024, OSL 1024, every request streamed.\n"
                f"# fault_tolerant: 79dc3673bb, logs/opt2-openloop-m31-{job}/openloop.rows.jsonl; kill = its first fault, "
                f"SIGKILL of rank {faults[0]['victim_ranks']} at {kill:.3f} (logs/{readout}:2).\n"
                f"# default: 5a75d47400 over main 678cdbf0ee's build, logs/hero-default-restart-m31-{job}/measured/"
                f"rows.0.jsonl; kill = SIGKILL of rank {restart['victim']} at {df_kill:.6f} (measured/kill.txt), then a "
                "full restart.\n"
                "# Bins: 10 s from each arm's first send (bin_start_s); tokens at each chunk's arrival, an ok request's chunk "
                "carrying its completion tokens / chunks, a failed request's chunk the mean of the ok chunks in its bin.\n"
                "# t_min = (bin centre - kill) / 60; in_flight = sent and not ended at the bin's end; failed_by_arrival = "
                "requests sent in the bin that failed.\n"
                f"# Window: bin centres {T_LO_MIN:+.1f} to {T_HI_MIN:+.1f} min after each arm's kill; the fault-tolerant arm "
                f"has {crashes_in_window} crash(es) inside it. {later} Events: {os.path.basename(prefix)}_events.csv. "
                "Written by tools/hero_pair_readout_m31.py.\n")
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["arm", "bin_start_s", "t_min", "tok_s", "arrivals", "in_flight", "failed_by_arrival"])
        for arm in ("fault_tolerant", "default"):
            for x in series[arm]:
                w.writerow([arm, f"{x['bin_start_s']:.0f}", f"{x['t_min']:.4f}", f"{x['tok_s']:.1f}", x["arrivals"],
                            x["in_flight"], x["failed_by_arrival"]])
    with open(prefix + "_events.csv", "w") as f:
        f.write(f"# Events of {os.path.basename(prefix)}.csv: t_s = seconds after the arm's kill. fault_tolerant rows "
                f"come from logs/{readout} (line given; rejoin = kill_to_commit_s + commit_to_rejoin_s); default "
                f"rows from logs/hero-default-restart-m31-{job}/measured/.\n")
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["arm", "event", "t_s", "detail", "source"])
        for arm, ev, t, detail, src in events:
            src = f"{readout}:{src}" if arm == "fault_tolerant" else src
            w.writerow([arm, ev, f"{t:.3f}", detail, src])
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
