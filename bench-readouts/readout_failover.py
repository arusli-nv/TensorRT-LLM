#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Recompute wide-EP failover timings from the raw per-fault files of a finished opt2 matrix job,
independent of (and to check) the driver's own summary.json numbers.

Usage:
    /usr/bin/python3.12 .wideep-ft-runs/claude/tools/readout_failover.py JOB [JOB ...]

JOB is a Slurm job id with a logs/opt2-matrix-<JOB>/<case>/ directory (every non-"configs"
subdirectory of opt2-matrix-<JOB> is treated as one case). Writes one
.wideep-ft-runs/claude/logs/readout-<JOB>.csv per job (one row per fault, every case of that job)
and prints a per-case median table with n.

Inputs, per case directory (see opt2_failover_driver.py, copied alongside each job's logs, for the
row format and the old outage()/rejoin definitions this supersedes):
  summary.json            "kinds" (comma list) and "kills" (int): the driver's (kind, k) loop shape.
  inject/req.<N>.done     line 1 = the wall time (time.time(), seconds) the injector actually fired
                          fault N, then one "pid=... rank=... cmd=..." line per signalled process;
                          N is assigned in strict (kind, k) loop order, so
                          N = kinds.index(kind) * kills + k.
  <kind><k>.rows.jsonl    one streamed request per line: start (wall s), ct (chunk arrival offsets
                          in ms from start), tok (completed output tokens), ok, end, exp, status,
                          errors, exc. Tokens are counted by splitting a row's "tok" evenly over its
                          recorded chunk arrivals (0 for a row with no chunks or not ok) -- the same
                          convention as the driver's Load class.
  server.node*.log        grep'd (never read whole) for "Membership transaction" lines; only the
                          lines matching TXN_RE below are parsed.
An open-loop run (logs/opt2-openloop-<job>/, one case "openloop") has one openloop.rows.jsonl for all
faults, fires inject/req.<N> in order (its first word is the kind) and keeps the driver's record per fault
in summary.json "faults"; it has no load waves, so its throughput columns stay empty.

Definitions (reviewed in logs/readout-review.md):
  kill              = inject/req.<N>.done's first line (the injector's wall time of fault i, on the
                      victim's node; transaction and chunk times are node 0's clock).
  victims           = the ranks of the processes the injector signalled (rank= in inject/req.<N>.done).
  failover txn      = first COMMITTED transaction whose removed_ranks cover the victims, detected in
                      [kill - 1 s, kill + 180 s]; none is an error (exit status 1), never a later fault's.
  kill_to_detect    = failover.detected - kill;  kill_to_commit = failover.ended - kill.
                      Crash detection is milliseconds and within the clock skew: quote it as under 20 ms.
  kill_to_begin     = failover.began - kill: for a hang, the detection wait (quote this, not kill_to_detect,
                      which is the stall start inferred from the progress reports).
  kill_to_first_token = first chunk arrival after failover.ended, minus kill.
  first_gap_end     = end of the first inter-chunk gap >= 0.5 s starting in [kill, kill + 1 s], minus
                      kill (the earlier, superseded definition; kept as a column).
  stale_burst       = chunk arrivals in (kill + 1 s, failover.ended): nonzero means chunks were
                      released before the commit.
  post_resume_stall = largest inter-chunk gap in [first token, first token + 30 s].
  rejoin txn        = next COMMITTED transaction whose added_ranks cover the victim ranks.
  rejoin_txn_s      = rejoin.ended - rejoin.began.
  commit_to_rejoin  = rejoin.began - failover.ended.
  rejoin_client_gap = largest inter-chunk gap overlapping [rejoin.began - 1 s, rejoin.ended + 2 s].
  Throughput windows are whole load periods P (summary.json steady_wave_s; empty without it): the
  closed loop of identical requests runs in waves of period P, and a window of partial periods depends on
  where the kill falls in a wave.
  healthy_tok_s     = tokens / s over the last whole periods (at most 7) ending at kill - 1 s, after
                      skipping the load's first period.
  degraded_tok_s    = tokens / s over whole periods from first token + 30 s up to rejoin.began - 1 s.
  degraded_pct      = degraded_tok_s / healthy_tok_s. It is the capacity left only when the survivors are
                      saturated (every rank's batch full in the server's iteration lines, as at 2048
                      concurrency); below saturation it is a latency ratio.
  failed_requests   = rows not ok, still in flight at kill or started by rejoin.ended + 60 s (or
                      kill + 60 s with no rejoin).
"""
import argparse
import bisect
import csv
import json
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path

TXN_RE = re.compile(
    r"Membership transaction: TransactionSummary\("
    r"generation=(?P<gen>\d+), outcome='(?P<outcome>\w+)', "
    r"removed_ranks=\((?P<removed>[^)]*)\), causes=\{[^}]*\}, "
    r"added_ranks=\((?P<added>[^)]*)\), "
    r"detected_unix_ms=(?P<detected>[\d.]+), "
    r"began_unix_ms=(?P<began>[\d.]+), "
    r"ready_unix_ms=(?P<ready>None|[\d.]+), "
    r"ended_unix_ms=(?P<ended>None|[\d.]+),"
)

MEDIAN_KEYS = ("kill_to_begin_s", "kill_to_commit_s", "kill_to_first_token_s", "commit_to_rejoin_s",
               "rejoin_txn_s", "degraded_pct")

CSV_COLUMNS = ("job", "commit", "case", "kind", "i", "req_idx", "victim_ranks", "kill_unix", "failover_gen",
               "kill_to_detect_s", "kill_to_begin_s", "kill_to_commit_s", "kill_to_first_token_s",
               "first_gap_end_s", "stale_burst", "post_resume_stall_s", "rejoin_gen", "rejoin_txn_s",
               "commit_to_rejoin_s", "rejoin_client_gap_s", "healthy_tok_s", "degraded_tok_s",
               "degraded_pct", "failed_requests", "total_requests", "old_kill_to_commit_s",
               "old_kill_to_first_token_s", "notes")
HEALTHY_PERIODS = 7


def ranks_str(ranks):
    return ",".join(str(r) for r in ranks)


def parse_ranks(text):
    return tuple(int(x) for x in text.split(",") if x.strip())


def to_s(ms_text):
    return None if ms_text == "None" else float(ms_text) / 1000.0


def load_transactions(case_dir):
    """Every parsed "Membership transaction" line across server*.log, sorted by detected time."""
    txns = []
    for log in sorted(case_dir.glob("server*.log")):
        out = subprocess.run(["rg", "-N", "Membership transaction", str(log)],
                              capture_output=True, text=True, timeout=120)
        if out.returncode not in (0, 1):  # 1 == no match, not an error
            raise RuntimeError(f"rg failed on {log}: {out.stderr}")
        for line in out.stdout.splitlines():
            m = TXN_RE.search(line)
            if not m:
                continue
            txns.append({
                "source": log.name, "generation": int(m["gen"]), "outcome": m["outcome"],
                "removed": parse_ranks(m["removed"]), "added": parse_ranks(m["added"]),
                "detected": to_s(m["detected"]), "began": to_s(m["began"]),
                "ready": to_s(m["ready"]), "ended": to_s(m["ended"]),
            })
    txns.sort(key=lambda t: t["detected"])
    return txns


class Chunks:
    """Chunk arrivals of one fault's rows.jsonl (streamed line by line), indexed for the readout."""

    def __init__(self, rows_path):
        self.path = rows_path
        self.rows = []
        points = []  # (wall arrival time, tokens it carries)
        with open(rows_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                self.rows.append(r)
                ct = r.get("ct") or ()
                per = (r.get("tok") or 0) / len(ct) if ct and r.get("ok") else 0.0
                points.extend((r["start"] + c / 1000.0, per) for c in ct)
        points.sort()
        self.load_start = min((r["start"] for r in self.rows), default=None)
        self.times = [t for t, _ in points]
        self.cum = [0.0]
        for _, per in points:
            self.cum.append(self.cum[-1] + per)

    def tok_per_s(self, t0, t1, min_span):
        if t0 is None or t1 is None or t1 - t0 < min_span:
            return None
        i, j = bisect.bisect_left(self.times, t0), bisect.bisect_left(self.times, t1)
        return round((self.cum[j] - self.cum[i]) / (t1 - t0), 1)

    def first_after(self, t):
        i = bisect.bisect_right(self.times, t)
        return self.times[i] if i < len(self.times) else None

    def count_in(self, t0, t1):
        return bisect.bisect_left(self.times, t1) - bisect.bisect_left(self.times, t0)

    def max_gap_in(self, t0, t1):
        if t0 is None:
            return None
        i, j = bisect.bisect_left(self.times, t0), bisect.bisect_right(self.times, t1)
        window = self.times[i:j]
        gaps = [b - a for a, b in zip(window, window[1:])]
        return round(max(gaps), 3) if gaps else None

    def first_gap_from(self, t0, t1, min_gap):
        """First adjacent-chunk gap >= min_gap whose start lies in [t0, t1]."""
        i = max(0, bisect.bisect_left(self.times, t0) - 1)
        for a, b in zip(self.times[i:], self.times[i + 1:]):
            if a > t1:
                break
            if a >= t0 and b - a >= min_gap:
                return a, b
        return None

    def max_gap_overlapping(self, w0, w1):
        i = max(0, bisect.bisect_left(self.times, w0) - 1)
        j = bisect.bisect_right(self.times, w1) + 1
        window = self.times[i:j]
        best = None
        for a, b in zip(window, window[1:]):
            if b > w0 and a < w1 and (best is None or b - a > best):
                best = b - a
        return round(best, 3) if best is not None else None


def load_summary(case_dir, notes):
    """The driver's (kind, k) loop shape and the steady load period P, from summary.json."""
    summary = case_dir / "summary.json"
    if not summary.exists():
        notes.append("ERROR: no summary.json: cannot derive the (kind, k) -> inject/req.<N> order")
        return None, None, None
    data = json.loads(summary.read_text())
    period = data.get("steady_wave_s")
    if not period:
        notes.append("no steady_wave_s in summary.json: throughput columns left empty")
    return data["kinds"].split(","), int(data["kills"]), period


def discover_openloop_faults(run_dir):
    """(kind, i, req_idx, rows_path) per fault of an open-loop run, in firing order."""
    rows_path = run_dir / "openloop.rows.jsonl"
    requests = sorted(run_dir.glob("inject/req.*[0-9]"), key=lambda p: int(p.suffix[1:]))
    return [(p.read_text().split()[0], int(p.suffix[1:]), int(p.suffix[1:]), rows_path) for p in requests]


def discover_faults(case_dir, kinds, kills):
    """(kind, i, req_idx, rows_path) per fault of a matrix case: one rows file per (kind, k)."""
    faults = []
    for p in sorted(case_dir.glob("*.rows.jsonl")):
        label = p.name[: -len(".rows.jsonl")]
        if label in ("calib", "warmup"):
            continue
        match = next(((k, label[len(k):]) for k in sorted(kinds, key=len, reverse=True)
                      if label.startswith(k) and label[len(k):].isdigit()), None)
        if match is None:
            continue
        kind, i = match
        faults.append((kind, int(i), kinds.index(kind) * kills + int(i), p))
    return faults


def old_cycle(case_dir, kind, i, req_idx):
    """The driver's own record of this fault from summary.json, if it was saved."""
    summary = json.loads((case_dir / "summary.json").read_text())
    if "faults" in summary:
        return summary["faults"][req_idx] if req_idx < len(summary["faults"]) else None
    for cycle in summary.get("cells", {}).get(kind, {}).get("cycles", []):
        if cycle.get("kill") == i and "error" not in cycle:
            return cycle
    return None


def whole_periods_tok_per_s(chunks, t0, t1, period, max_periods=None, align_end=False):
    """tokens / s over the largest whole number of periods inside [t0, t1], anchored at t0 (or t1)."""
    if None in (t0, t1, period):
        return None
    n = math.floor((t1 - t0) / period)
    if max_periods is not None:
        n = min(n, max_periods)
    if n < 1:
        return None
    if align_end:
        return chunks.tok_per_s(t1 - n * period, t1, min_span=0)
    return chunks.tok_per_s(t0, t0 + n * period, min_span=0)


def process_fault(job, build, case, case_dir, kind, i, req_idx, period, txns, chunks):
    notes = []
    done = case_dir / "inject" / f"req.{req_idx}.done"
    if not done.exists():
        notes.append(f"ERROR: missing inject/req.{req_idx}.done")
        return None, notes
    lines = done.read_text().splitlines()
    kill = float(lines[0])
    victims = tuple(sorted({int(m) for line in lines[1:] for m in re.findall(r"\brank=(\d+)", line)}))
    if not victims:
        notes.append(f"ERROR: inject/req.{req_idx}.done names no signalled rank")
        return None, notes

    failover = next((t for t in txns if t["outcome"] == "COMMITTED" and set(victims) <= set(t["removed"])
                     and kill - 1.0 <= t["detected"] <= kill + 180.0), None)
    if failover is None:
        notes.append(f"ERROR: no COMMITTED transaction removing ranks {ranks_str(victims)} detected within "
                     f"[kill - 1 s, kill + 180 s] of kill {kill}")
        return None, notes
    extra = sorted(set(failover["removed"]) - set(victims))
    if extra:
        notes.append(f"failover gen={failover['generation']} also removed ranks {ranks_str(extra)}")
    commit = failover["ended"]

    first_tok_t = chunks.first_after(commit)
    gap = chunks.first_gap_from(kill, kill + 1.0, 0.5)
    rejoin = next((t for t in txns if t["outcome"] == "COMMITTED" and t["detected"] > failover["ended"]
                   and set(victims) <= set(t["added"])), None)
    if rejoin is None:
        notes.append(f"no rejoin transaction found for ranks {victims} (job may have ended first)")

    steady_start = chunks.load_start + period if period and chunks.load_start is not None else None
    healthy = whole_periods_tok_per_s(chunks, steady_start, kill - 1, period, HEALTHY_PERIODS, align_end=True)
    degraded = whole_periods_tok_per_s(chunks, first_tok_t + 30 if first_tok_t else None,
                                       rejoin["began"] - 1 if rejoin else None, period)
    degraded_pct = round(100 * degraded / healthy, 1) if healthy and degraded else None

    window_end = (rejoin["ended"] if rejoin else kill) + 60
    failed = sum(1 for r in chunks.rows
                 if not r.get("ok") and r.get("end", math.inf) >= kill - 1 and r["start"] <= window_end)

    old = old_cycle(case_dir, kind, i, req_idx)
    if old is None:
        notes.append("no driver cycle recorded in summary.json for this fault (likely cut short)")

    row = {
        "job": job, "commit": build, "case": case, "kind": kind, "i": i, "req_idx": req_idx,
        "victim_ranks": ranks_str(victims), "kill_unix": round(kill, 3),
        "failover_gen": failover["generation"],
        "kill_to_detect_s": round(failover["detected"] - kill, 3),
        "kill_to_begin_s": round(failover["began"] - kill, 3),
        "kill_to_commit_s": round(commit - kill, 3),
        "kill_to_first_token_s": round(first_tok_t - kill, 3) if first_tok_t else None,
        "first_gap_end_s": round(gap[1] - kill, 3) if gap else None,
        "stale_burst": chunks.count_in(kill + 1.0, commit),
        "post_resume_stall_s": chunks.max_gap_in(first_tok_t, first_tok_t + 30) if first_tok_t else None,
        "rejoin_gen": rejoin["generation"] if rejoin else None,
        "rejoin_txn_s": round(rejoin["ended"] - rejoin["began"], 3) if rejoin else None,
        "commit_to_rejoin_s": round(rejoin["began"] - commit, 3) if rejoin else None,
        "rejoin_client_gap_s": chunks.max_gap_overlapping(rejoin["began"] - 1, rejoin["ended"] + 2)
                                if rejoin else None,
        "healthy_tok_s": healthy, "degraded_tok_s": degraded, "degraded_pct": degraded_pct,
        "failed_requests": failed, "total_requests": len(chunks.rows),
        "old_kill_to_commit_s": old.get("kill_to_commit_s") if old else None,
        "old_kill_to_first_token_s": old.get("kill_to_first_token_s") if old else None,
        "notes": "; ".join(notes),
    }
    return row, notes


def median_table(rows):
    """Median [min-max] per (case, kind): a case mixes fault kinds, and n is small."""
    groups = sorted({(r["case"], r["kind"]) for r in rows})
    header = ["case", "kind", "n"] + list(MEDIAN_KEYS)
    widths = [max(len(h), 10) for h in header[:3]] + [max(len(h), 22) for h in header[3:]]
    print(" | ".join(h.ljust(w) for h, w in zip(header, widths)))
    for case, kind in groups:
        group = [r for r in rows if (r["case"], r["kind"]) == (case, kind)]
        vals = [case, kind, str(len(group))]
        for key in MEDIAN_KEYS:
            xs = [r[key] for r in group if r[key] is not None]
            vals.append(f"{statistics.median(xs):.3f} [{min(xs):.3f}-{max(xs):.3f}]" if xs else "-")
        print(" | ".join(v.ljust(w) for v, w in zip(vals, widths)))


def run_job(job, logs_root, out_dir, all_notes):
    job_dir = logs_root / f"opt2-matrix-{job}"
    openloop = not job_dir.exists()
    if openloop:
        job_dir = logs_root / f"opt2-openloop-{job}"
    commit_txt = job_dir / "commit.txt"
    build = commit_txt.read_text().split()[0] if commit_txt.exists() else ""
    if not build:
        all_notes.append(f"{job}: no commit.txt: the commit column is empty")
    cases = []  # (case, case_dir, period, faults)
    if openloop:
        cases.append(("openloop", job_dir, None, discover_openloop_faults(job_dir)))
    else:
        for case_dir in sorted(p for p in job_dir.iterdir() if p.is_dir() and p.name != "configs"):
            notes = []
            kinds, kills, period = load_summary(case_dir, notes)
            all_notes.extend(f"{job}/{case_dir.name}: {n}" for n in notes)
            if kinds is not None:
                cases.append((case_dir.name, case_dir, period, discover_faults(case_dir, kinds, kills)))
    rows = []
    for case, case_dir, period, faults in cases:
        txns = load_transactions(case_dir)
        chunks = None
        for kind, i, req_idx, rows_path in faults:
            if chunks is None or chunks.path != rows_path:
                chunks = Chunks(rows_path)
            row, notes = process_fault(job, build, case, case_dir, kind, i, req_idx, period, txns, chunks)
            all_notes.extend(f"{job}/{case} {kind}{i}: {n}" for n in notes)
            if row:
                rows.append(row)
    out_path = out_dir / f"readout-{job}.csv"
    tmp = out_dir / f".readout-{job}.csv.tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(out_path)
    print(f"wrote {out_path} ({len(rows)} faults)")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs", nargs="+",
                    help="Slurm job ids with a logs/opt2-matrix-<job>/ or logs/opt2-openloop-<job>/ directory")
    ap.add_argument("--logs-root", default=str(Path(__file__).resolve().parent.parent / "logs"))
    args = ap.parse_args()
    logs_root = Path(args.logs_root)
    all_notes = []
    for job in args.jobs:
        print(f"\n=== job {job} ===")
        rows = run_job(job, logs_root, logs_root, all_notes)
        if rows:
            median_table(rows)
    if all_notes:
        print("\n=== ambiguities ===")
        for n in all_notes:
            print(n)
    return 1 if any("ERROR:" in n for n in all_notes) else 0


if __name__ == "__main__":
    sys.exit(main())
