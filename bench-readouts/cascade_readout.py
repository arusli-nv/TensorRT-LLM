"""Derive slide 28's cascade chart data for an open-loop job from its raw files.

Usage: python3 tools/cascade_readout.py <job> [write]; with "write" it writes
design/data/cascade_<job>.csv (10 s throughput bins) and cascade_<job>_events.csv.
"""
import bisect
import csv
import json
import re
import subprocess
import sys

W = "/lustre/fs1/portfolios/coreai/projects/coreai_comparch_trtllm/users/arusli/src/TensorRT-LLM/.wideep-ft-runs/claude"
TXN = re.compile(r"generation=(\d+), outcome='(\w+)', removed_ranks=\(([^)]*)\), causes=\{[^}]*\}, "
                 r"added_ranks=\(([^)]*)\), detected_unix_ms=([\d.]+), began_unix_ms=([\d.]+), "
                 r"ready_unix_ms=(?:None|[\d.]+), ended_unix_ms=([\d.]+)")
BIN = 10.0


def ranks(s):
    return tuple(int(x) for x in s.replace(",", " ").split())


def main(job, write):
    d = f"{W}/logs/opt2-openloop-{job}"
    t0 = float(open(f"{d}/load_start").read())
    kills = []
    for i in range(3):
        text = open(f"{d}/inject/req.{i}.done").read()
        kills.append((float(text.split("\n")[0]), int(re.search(r"rank=(\d+)", text).group(1))))
    out = subprocess.run(["rg", "-o", "Membership transaction: TransactionSummary\\(.*", f"{d}/server.node0.log"],
                         capture_output=True, text=True).stdout
    txns = {}
    for m in TXN.finditer(out):
        gen = int(m.group(1))
        if m.group(2) == "COMMITTED":
            txns[gen] = (ranks(m.group(3)), ranks(m.group(4)), float(m.group(6)) / 1e3, float(m.group(7)) / 1e3)
    n = ok = full = not200 = retry = errs = exc = 0
    arrivals, starts, ends = [], [], []
    for line in open(f"{d}/openloop.rows.jsonl"):
        r = json.loads(line)
        n += 1
        ok += bool(r["ok"])
        full += bool(r["ok"]) and r["tok"] == r["exp"]
        not200 += r["status"] != 200
        retry += r["retry_after"] is not None
        errs += bool(r["errors"])
        exc += r["exc"] is not None
        starts.append(r["start"])
        if r["ok"]:
            ends.append(r["end"])
        if r["ok"] and r["ct"]:
            per = r["tok"] / len(r["ct"])
            arrivals.extend((r["start"] + c / 1e3, per) for c in r["ct"])
    arrivals.sort()
    times = [a for a, _ in arrivals]
    print(f"job {job}: rows {n}, ok {ok}, ok at full length {full}, status!=200 {not200}, retry_after {retry}, "
          f"error events {errs}, exceptions {exc}")
    events = [(0.0, "load start")]
    for i, (kill, rank) in enumerate(kills):
        fo = next(g for g, t in sorted(txns.items()) if t[0] == (rank,))
        rj = next(g for g, t in sorted(txns.items()) if t[1] == (rank,))
        commit, rj_began, rj_ended = txns[fo][3], txns[rj][2], txns[rj][3]
        first = times[bisect.bisect_right(times, commit)]
        print(f"  kill r{rank} at {kill - t0:.2f} s (gap to previous {kill - kills[i - 1][0] if i else 0:.2f} s): "
              f"commit gen {fo} {commit - kill:.3f} s, first token {first - kill:.3f} s, "
              f"rejoin gen {rj} began {rj_began - commit:.3f} s after commit, pause {rj_ended - rj_began:.3f} s")
        events += [(kill - t0, f"kill r{rank} (SIGKILL, injector wall time)"),
                   (commit - t0, f"gen {fo} COMMITTED (r{rank} removed; server transaction end)"),
                   (rj_ended - t0, f"gen {rj} COMMITTED (r{rank} rejoin; server transaction end)")]
    events.sort()
    nbins = int((max(times) - t0) // BIN) + 1
    tok = [0.0] * nbins
    for a, per in arrivals:
        tok[int((a - t0) // BIN)] += per
    offered = [0] * nbins
    for s in starts:
        offered[min(int((s - t0) // BIN), nbins - 1)] += 1
    done = [0] * nbins
    for e in ends:
        done[min(int((e - t0) // BIN), nbins - 1)] += 1
    out_at = []
    for b in range(nbins):
        t = t0 + b * BIN
        k = sum(1 for kill, rank in kills
                if txns[next(g for g, x in txns.items() if x[0] == (rank,))][3] <= t
                < txns[next(g for g, x in txns.items() if x[1] == (rank,))][3])
        out_at.append(16 - k)
    win = [round(tok[b] / BIN) for b in range(int(260 // BIN), int(780 // BIN))]
    print(f"  tok/s bins 260-780 s: min {min(win)}, max {max(win)}")
    if write:
        with open(f"{W}/design/data/cascade_{job}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_s", "output_tok_per_s", "active_ranks", "offered_req_s", "completed_req_s"])
            for b in range(nbins):
                w.writerow([int(b * BIN), round(tok[b] / BIN, 1), out_at[b], offered[b] / BIN, done[b] / BIN])
        with open(f"{W}/design/data/cascade_{job}_events.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_s", "event"])
            for t, e in events:
                w.writerow([f"{t:.2f}", e])


if __name__ == "__main__":
    main(int(sys.argv[1]), len(sys.argv) > 2 and sys.argv[2] == "write")
