"""Build the chart inputs that the final benchmark (FT b286618dd9, main ad2ed4a46f) measures.

Shards: the VALID F32 shards of pack-R1-FINAL-9377774 (DeepSeek-R1) and pack-DS-FINAL-9377775 (MiniMax-M3.1, the m3_*
files) in logs/final-digest/final/shards.csv. Per case it reads the small files (bench/before.0-l<load>.log,
status.jsonl, result.json, external_join_verdict.txt), the server logs only through grep for the membership, restore,
memory and rank 0 [metrics] lines, and bench/loss-load.stamps.json (per-request token stamps). Sources: SOURCES.md.
--suite final2: the final2 packs (FT 3306c2bc75; pack-R1-FINAL-9403565, pack-DS-FINAL-9403566) from
logs/final-digest/final2, written to design/data-final2, plus main's warm restart and the open-loop timeline from that
digest's restart.csv, timeline.csv and timeline_kills.csv; main's restart phases (restart_phases.csv,
m3_restart_phases.csv) come from the restart cases' result.json and relaunch server.rank0.log. A chart input final2
does not provide (a model with no VALID F32 shard yet) is copied from design/data and listed in FALLBACK.txt
(tab-separated: file, what it holds, its origin; "none" when nothing is copied). SUITE.json gives charts.py the suite's label and model names.
Usage: /usr/bin/python3 build_final.py [--suite final|final2]
"""

import argparse
import csv
import datetime
import glob
import json
import os
import re
import shutil
import statistics
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
W = os.path.dirname(os.path.dirname(HERE))
SUITES = {"final": ("final", {"R1": "pack-R1-FINAL-9377774", "DS": "pack-DS-FINAL-9377775"}, HERE,
                    "final benchmark (FT b286618dd9)"),
          "final2": ("final2", {"R1": "pack-R1-FINAL-9403565", "DS": "pack-DS-FINAL-9403566"},
                     os.path.join(os.path.dirname(HERE), "data-final2"), "final2 benchmark (FT 3306c2bc75)")}
_ap = argparse.ArgumentParser()
_ap.add_argument("--suite", choices=sorted(SUITES), default="final")
SUITE = _ap.parse_args().suite
_digest, PACKS, OUT, LABEL = SUITES[SUITE]
FINAL = os.path.join(W, "logs", "final-digest", _digest)
os.makedirs(OUT, exist_ok=True)
# Log seconds are node 0's wall clock in PST (UTC-8 on 2026-11-26/27).
PST = datetime.timezone(datetime.timedelta(hours=-8))
LO, HI = -10, 30


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


WRITTEN = set()


def write(name, cols, out):
    WRITTEN.add(name)
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out)
    print("wrote", name, len(out), "rows")


def rel(path):
    return os.path.relpath(path, W)


def grep(path, pattern):
    """Every line of path matching the POSIX extended regex pattern (no \\d): [(1-based line number, line)]."""
    out = subprocess.run(["timeout", "300", "grep", "-n", "-E", pattern, path], capture_output=True, text=True)
    assert out.returncode in (0, 1), (path, out.stderr)
    return [(int(n), line) for n, line in (s.split(":", 1) for s in out.stdout.splitlines())]


def first(path, pattern):
    hits = grep(path, pattern)
    assert hits, (path, pattern)
    return hits[0]


def metrics_after(path, start, count=600):
    """The first count rank 0 [metrics] lines after line start: [(line number, iter, unix second, ctx, gen)]."""
    out = subprocess.run(["bash", "-c", f"timeout 300 tail -n +{start + 1} '{path}' | "
                          f"grep -n -m {count} -F '[metrics][RANK 0]'"], capture_output=True, text=True)
    res = []
    for s in out.stdout.splitlines():
        n, line = s.split(":", 1)
        m = re.search(r"iter = (\d+),.*timestamp = ([\d-]+ [\d:]+),.*'num_ctx_requests': (\d+),.*"
                      r"'num_generation_tokens': (\d+)", line)
        t = datetime.datetime.strptime(m.group(2), "%Y-%m-%d %H:%M:%S").replace(tzinfo=PST).timestamp()
        res.append((start + int(n), int(m.group(1)), t, int(m.group(3)), int(m.group(4))))
    return res


def log_second(line):
    t = re.match(r"\[(\d\d/\d\d/\d{4}-[\d:]+)\]", line).group(1)
    return datetime.datetime.strptime(t, "%m/%d/%Y-%H:%M:%S").replace(tzinfo=PST).timestamp()


def tx_fields(line):
    g = {k: float(re.search(k + r"=([\d.]+)", line).group(1))
         for k in ("detected_unix_ms", "began_unix_ms", "ready_unix_ms", "ended_unix_ms")}
    g["generation"] = int(re.search(r"generation=(\d+)", line).group(1))
    for k in ("removed_ranks", "added_ranks"):
        g[k] = sorted(int(x) for x in re.search(k + r"=\(([\d, ]*)\)", line).group(1).replace(",", " ").split())
    return g


def mmm(vals):
    return "/".join(str(round(v)) for v in (min(vals), statistics.median(vals), max(vals)))


def stamps(case):
    with open(os.path.join(case, "bench", "loss-load.stamps.json")) as f:
        return json.load(f)["requests"]


def token_times(reqs):
    """(unix time, output tokens) of every token stamp; a stamp carries output_tokens / stamps of its request, as in
    final-digest/final/aggregate_final.py rate()."""
    for q in reqs:
        if q.get("ttft") is None or not q["output_tokens"]:
            continue
        w, t = q["output_tokens"] / (len(q["itl"]) + 1), q["start"] + q["ttft"]
        yield t, w
        for d in q["itl"]:
            t += d
            yield t, w


def recompute_s(reqs, commit):
    """Commit to the first token after the commit of the last surviving in-flight request (posthoc.py method)."""
    firsts = []
    for q in reqs:
        if not (q["ok"] and q["start"] < commit and (q["end"] or 0) > commit and q["ttft"] is not None):
            continue
        t = q["start"] + q["ttft"]
        if t <= commit:
            for d in q["itl"] or []:
                t += d
                if t > commit:
                    break
            else:
                continue
        firsts.append(t)
    return round(max(firsts) - commit, 2)


valid = {(r["pack"], r["shard"]) for r in rows(os.path.join(FINAL, "shards.csv")) if r["status"] == "VALID"}
cases = [r for r in rows(os.path.join(FINAL, "all_cases.csv"))
         if r["pack"] in PACKS.values() and r["type"] == "F32" and (r["pack"], r["shard"]) in valid
         and r["status"] == "VALID"]
ARM = {"main": "main", "fton": "ft", "ftoff": "ftoff"}

# healthy.csv / m3_healthy.csv: before.0 at l32 and l128 of every arm of every F32 shard.
cols = ["mode", "load_per_gpu", "job", "arm", "arm_order", "output_tok_s_total", "output_tok_s_per_gpu", "tpot_p50_ms",
        "source"]
for model, name in (("R1", "healthy.csv"), ("DS", "m3_healthy.csv")):
    if not any(c["model"] == model for c in cases):
        continue  # no VALID F32 shard of this model (yet): FALLBACK below
    out = []
    for c in (c for c in cases if c["model"] == model):
        for load in (32, 128):
            log = os.path.join(W, c["path"], "bench", f"before.0-l{load}.log")
            ln_thr, l_thr = first(log, r"^Output token throughput \(tok/s\):")
            ln_tp, l_tp = first(log, r"^P50 TPOT \(ms\):")
            thr = float(l_thr.split()[-1])
            assert abs(thr - float(c[f"thr_before.0-l{load}"])) < 0.01, (log, thr)
            out.append(dict(mode=c["mode"], load_per_gpu=load, job=c["shard"], arm=ARM[c["arm"]],
                            arm_order=int(c["case"][:2]), output_tok_s_total=round(thr, 2),
                            output_tok_s_per_gpu=round(thr / 16, 2), tpot_p50_ms=float(l_tp.split()[-1]),
                            source=f"{rel(log)}:{ln_thr} (tok/s), :{ln_tp} (TPOT p50)"))
    if model == "DS":
        for r in out:
            r["alias_affected"] = "not_assessed"
        cols = cols[:-1] + ["alias_affected", "source"]
    write(name, cols, out)

STEP_COLS = []
for s in ("first_step", "first_gen_step", "first_decode_step"):
    STEP_COLS += [f"kill_to_{s}_end_ms_lo_clamped", f"{s}_iter", f"{s}_ctx_requests", f"{s}_gen_tokens",
                  f"{s}_log_second", f"kill_to_{s}_end_ms_hi", f"src_{s}"]
PHASES = (("restore_total", None), ("kv_cache_shrink", "KV cache shrink"), ("remap", "remap"), ("back", "back"),
          ("load", "load"), ("install", "install"))
TABLE = ["job", "mode", "cycle", "kind", "victims", "kill->commit (server) s", "detect_to_propose ms",
         "propose_to_ready ms", "ready_to_installed ms", "restore total ms", "prepare ms", "request gather ms",
         "KV cache shrink ms", "remap ms", "back ms", "load ms", "install ms", "rearm ms", "N-K tok/s",
         "healthy tok/s (FT)", "% healthy", "% proportional (healthy)", "main healthy tok/s", "% T0"]
main_thr = {c["shard"]: float(c["thr_before.0-l32"]) for c in cases if c["arm"] == "main"}
failover = {"R1": [], "DS": []}
tables = {"R1": [], "DS": []}
rejoin, windows, series, memory = [], [], [], []
for c in (c for c in cases if c["arm"] == "fton"):
    model, case = c["model"], os.path.join(W, c["path"])
    kind = c["shard"].split(".")[3]
    victims = sorted(int(v) for v in c["victims"].split(";"))
    with open(os.path.join(case, "result.json")) as f:
        cycle = json.load(f)["cycles"][0]
    kill = cycle["kill_unix"]
    r0 = os.path.join(case, "server.rank0.log")
    ranklogs = sorted(glob.glob(os.path.join(case, "server.rank*.log")))
    member = grep(r0, r"Membership: MembershipRecord|Membership transaction: TransactionSummary")
    txs = [(n, tx_fields(line)) for n, line in member if "TransactionSummary" in line and "'COMMITTED'" in line]
    n_tx, tx = next((n, t) for n, t in txs if t["removed_ranks"] == victims)
    n_adm, adm = next((n, t) for n, t in txs if t["added_ranks"] == victims)
    g, commit = tx["generation"], tx["ended_unix_ms"] / 1e3
    assert abs(log_second(dict(member)[n_tx]) - int(commit)) <= 1, (case, commit)
    assert abs(commit - kill - float(c["commit_tx_s"])) < 1e-3, (case, commit - kill, c["commit_tx_s"])
    n_res, l_res = [(n, line) for n, line in member if n < n_tx and f"generation={g}," in line
                    and "COMMITTED" in line and "MembershipRecord" in line][-1]
    resume = int(re.search(r"ResumeState\(iteration=(\d+)", l_res).group(1))
    steps = metrics_after(r0, n_tx)
    aborted = next((n for n, it, *_ in steps if it == resume + 1), None)
    after = [s for s in steps if s[1] > resume + 1]
    picks = {"first_step": after[0], "first_gen_step": next(s for s in after if s[4] > 0),
             "first_decode_step": next(s for s in after if s[3] == 0 and s[4] > 0)}
    d = dict(job=c["shard"], mode=c["mode"], cycle=0, kind=kind, victims="+".join(map(str, victims)),
             kill_to_commit_s=round(commit - kill, 3), transaction_generation=g, kill_unix_s=round(kill, 3),
             commit_unix_s=commit, resume_iteration=resume, src_kill=f"{rel(case)}/result.json (cycles[0].kill_unix)",
             src_commit=f"{rel(r0)}:{n_tx}", src_resume=f"{rel(r0)}:{n_res}",
             aborted_iteration_metrics_after_commit=f"{rel(r0)}:{aborted}" if aborted else "")
    for s, (n, it, t, ctx, gen) in picks.items():
        d.update({f"kill_to_{s}_end_ms_lo_clamped": round((max(t, commit) - kill) * 1e3), f"{s}_iter": it,
                  f"{s}_ctx_requests": ctx, f"{s}_gen_tokens": gen,
                  f"{s}_log_second": datetime.datetime.fromtimestamp(t, PST).strftime("%m/%d/%Y-%H:%M:%S"),
                  f"kill_to_{s}_end_ms_hi": round((t + 1 - kill) * 1e3), f"src_{s}": f"{rel(r0)}:{n}"})
    # Every survivor's restore line for generation g, from the node logs (each carries its own node's ranks).
    restore = {}
    for log in ranklogs:
        for n, line in grep(log, rf"Rank [0-9]+ restored membership generation {g} in "):
            rank = int(re.search(r"Rank (\d+) restored", line).group(1))
            ph = dict((k, float(v)) for k, v in re.findall(r"([A-Za-z][A-Za-z ]*?) (\d+) ms", line.split("Phases:")[1]))
            ph["restore_total"] = float(re.search(r"generation \d+ in (\d+) ms", line).group(1))
            restore[rank] = (log, n, line, ph)
    survivors = [r for r in range(16) if r not in victims]
    assert sorted(restore) == survivors, (case, sorted(restore))
    ph = {k: [restore[r][3].get(lab or k, 0.0) for r in survivors] for k, lab in PHASES}
    for k in ("prepare", "request gather", "rearm"):
        ph[k] = [restore[r][3].get(k, 0.0) for r in survivors]
    d.update(kill_to_detected_s=round(tx["detected_unix_ms"] / 1e3 - kill, 3),
             detect_to_propose_ms=round(tx["began_unix_ms"] - tx["detected_unix_ms"], 1),
             propose_to_ready_ms=round(tx["ready_unix_ms"] - tx["began_unix_ms"], 1),
             ready_to_installed_ms=round(tx["ended_unix_ms"] - tx["ready_unix_ms"], 1))
    for k, _ in PHASES:
        v = ph[k]
        d.update({f"{k}_ms_min": round(min(v)), f"{k}_ms_median": round(statistics.median(v)),
                  f"{k}_ms_max": round(max(v))})
    ref, deg, act = float(c["ref_thr"]), float(c["deg_thr"]), int(c["deg_active_gpus"])
    d.update(nk_tok_s=round(deg), healthy_ft_l32_tok_s=round(ref), nk_pct_of_healthy=round(100 * deg / ref, 1),
             nk_pct_of_proportional=round(100 * deg / (ref * act / 16), 1),
             main_healthy_l32_tok_s=round(main_thr[c["shard"]]), commit_to_first_step_s="",
             src_detected=f"{rel(r0)}:{n_tx}")
    failover[model].append(d)
    tables[model].append([d["job"], d["mode"], 0, kind, d["victims"], d["kill_to_commit_s"],
                          round(d["detect_to_propose_ms"]), round(d["propose_to_ready_ms"]),
                          round(d["ready_to_installed_ms"]), mmm(ph["restore_total"]), mmm(ph["prepare"]),
                          mmm(ph["request gather"]), mmm(ph["kv_cache_shrink"]), mmm(ph["remap"]), mmm(ph["back"]),
                          mmm(ph["load"]), mmm(ph["install"]), mmm(ph["rearm"]), d["nk_tok_s"],
                          d["healthy_ft_l32_tok_s"], d["nk_pct_of_healthy"], d["nk_pct_of_proportional"],
                          d["main_healthy_l32_tok_s"], "n/a"] + (["not_assessed"] if model == "DS" else []))
    rejoin.append(dict(job=c["shard"], model=model, mode=c["mode"], cycle=0, kind=kind, added_ranks=d["victims"],
                       admission_generation=adm["generation"], join_gap_s="", main_longest_gap_same_window_s="",
                       install_s=round((adm["ended_unix_ms"] - adm["began_unix_ms"]) / 1e3, 3),
                       began_unix_ms=adm["began_unix_ms"], ready_unix_ms=adm["ready_unix_ms"],
                       ended_unix_ms=adm["ended_unix_ms"], src_install=f"{rel(r0)}:{n_adm}", src_join_gap=""))
    if model != "R1":
        continue
    reqs = stamps(case)
    d["recompute_s"] = recompute_s(reqs, commit)
    d["src_recompute"] = f"{rel(case)}/bench/loss-load.stamps.json"
    if kind != "node":
        continue
    vpath = os.path.join(case, "external_join_verdict.txt")
    ln_w, l_w = first(vpath, r"^EXTERNAL_JOIN_WINDOW ")
    ln_p, l_p = first(vpath, r"^EXTERNAL_JOIN_REPORT pause ")
    m = re.search(r"kill->commit ([\d.]+) s, kill->release ([\d.]+) s .*release->relaunch ([\d.]+) s, "
                  r"relaunch->first forward ([\d.]+) s, .*relaunch->rejoin commit ([\d.]+) s,", l_w)
    pause = round(float(re.search(r"max_s=([\d.]+)", l_p).group(1)), 3)
    windows.append(dict(job=c["shard"], kill_to_commit_s=m.group(1), kill_to_release_s=m.group(2),
                        release_to_relaunch_s=m.group(3), relaunch_to_first_forward_s=m.group(4),
                        relaunch_to_rejoin_commit_s=m.group(5), pause_s=pause,
                        source=f"{rel(vpath)}:{ln_w} (window), :{ln_p} (pause)"))
    # r1_join_series.csv: client tokens per 1 s bin around the kill and around the joining node's ready report
    # (the admission's began stamp, the start of the survivors' pause). in_flight = the client's requests in flight at
    # the bin midpoint (sent, not yet completed: start <= t < end) and of those the ones still awaiting their first
    # token (t < start + ttft). The closed-loop client sends in waves: a new wave's requests all await their first
    # token while the engine prefills them, and little is decoded until they have it.
    anchors = (("failure", kill), ("ready", adm["began_unix_ms"] / 1e3))
    bins = {a: [0.0] * (HI - LO) for a, _ in anchors}
    for t, w in token_times(reqs):
        for anchor, t0 in anchors:
            k = int((t - t0 - LO) // 1)
            if 0 <= k < HI - LO:
                bins[anchor][k] += w
    for anchor, _ in anchors:
        for k, tok in enumerate(bins[anchor]):
            mid = LO + k + 0.5
            gpus = (16 if mid < commit - kill else 12) if anchor == "failure" else (12 if mid < pause else 16)
            # requests sent and not yet completed at the bin midpoint (stamps start <= t < end)
            t_mid = dict(anchors)[anchor] + mid
            in_flight = [q for q in reqs if q["start"] <= t_mid < q["end"]]
            awaiting = sum(1 for q in in_flight if q["ttft"] is None or t_mid < q["start"] + q["ttft"])
            series.append(dict(job=c["shard"], anchor=anchor, t_s=mid, output_tok_s=round(tok, 1), active_gpus=gpus,
                               in_flight=len(in_flight), awaiting_first_token=awaiting))
    del reqs
    if c["mode"] != "none":
        continue
    # r1_node_restore_memory.csv: the 12 survivors of the R1 node loss without EPLB.
    # A rank's staging line is the last one before its restore line in the same log.
    staged = {}
    for log in ranklogs:
        for n, line in grep(log, r"Rank [0-9]+ staged [0-9]+ experts out"):
            r = int(re.search(r"Rank (\d+) staged", line).group(1))
            if r in restore and restore[r][0] == log and n < restore[r][1]:
                staged[r] = (log, n, line)
    returned = {int(re.search(r"Rank (\d+) returned", line).group(1)): (log, n, line) for log in ranklogs
                for n, line in grep(log, rf"Rank [0-9]+ returned memory to the KV cache pool after membership generation "
                                         rf"{adm['generation']}:")}
    n_ws, l_ws = first(r0, r"Allocating workspace with size")
    ws = int(re.search(r"size (\d+) bytes", l_ws).group(1))
    for r in survivors:
        log, n, line, p = restore[r]
        lm = re.search(r"Loaded (\d+) experts \((\d+) bytes\), KV cache quota (\d+) -> (\d+) bytes \((\d+) bytes "
                       r"needed, (\d+) bytes of owed workspace rows, (\d+) bytes free, (\d+) requests preempted", line)
        le, lb, qb, qa, need, owed, free, pre = map(int, lm.groups())
        slog, sn, sline = staged[r]
        sm = re.search(r"staged (\d+) experts out and (\d+) in \((\d+) bytes\) in (\d+) workspace chunks in (\d+) ms",
                       sline)
        rlog, rn, rline = returned[r]
        rm = re.search(r"released (\d+) bytes of empty spare slots.*grew the KV cache quota by (\d+) to (\d+) bytes",
                       rline)
        memory.append(dict(
            job=c["shard"], case=c["case"], cycle=0, kind=kind, lost_ranks=d["victims"], generation=g, rank=r,
            loaded_experts=le, loaded_bytes=lb, bytes_per_loaded_expert=lb // le if le else "",
            staged_in_experts=sm.group(2), staged_out_experts=sm.group(1), staged_bytes=sm.group(3),
            staged_chunks=sm.group(4), staged_ms=sm.group(5), kv_quota_before_bytes=qb, kv_quota_after_bytes=qa,
            kv_shrink_bytes=qb - qa, kv_bytes_needed=need, owed_workspace_bytes=owed, free_bytes_logged=free,
            requests_preempted=pre, kv_shrink_ms=round(p.get("KV cache shrink", 0)), restore_ms=round(p["restore_total"]),
            src_restore=f"{rel(log)}:{n}", src_staged=f"{rel(slog)}:{sn}", restore_bytes_minus_loaded_bytes=need - lb,
            a2a_workspace_logged_bytes=ws, src_a2a_workspace=f"{rel(r0)}:{n_ws} (NVLinkOneSided workspace, rank 0's node)",
            released_spare_bytes_after_rejoin=rm.group(1), kv_quota_grown_by_after_rejoin=rm.group(2),
            kv_quota_after_rejoin_bytes=rm.group(3), src_after_rejoin=f"{rel(rlog)}:{rn}",
            kv_quota_after_rejoin_equals_before_loss=int(rm.group(3)) == qb))

V2 = ["job", "mode", "cycle", "kind", "victims", "kill_to_commit_s", "kill_to_detected_s", "transaction_generation",
      "detect_to_propose_ms", "propose_to_ready_ms", "ready_to_installed_ms"]
V2 += [f"{k}_ms_{s}" for k, _ in PHASES for s in ("min", "median", "max")]
V2 += ["commit_to_first_step_s", "recompute_s", "nk_tok_s", "healthy_ft_l32_tok_s", "nk_pct_of_healthy",
       "nk_pct_of_proportional", "main_healthy_l32_tok_s", "src_table", "src_detected", "src_recompute", "kill_unix_s",
       "commit_unix_s", "src_kill", "src_commit", "resume_iteration", "src_resume",
       "aborted_iteration_metrics_after_commit"] + STEP_COLS
M3V2 = ["job", "mode", "cycle", "kind", "victims", "kill_to_commit_s", "transaction_generation", "kill_unix_s",
        "commit_unix_s", "resume_iteration", "src_table", "src_kill", "src_commit", "src_resume",
        "aborted_iteration_metrics_after_commit"] + STEP_COLS + ["alias_affected"]
for model, csv_name, md_name, schema in (("R1", "failover.v2.csv", "r1_failover_table.md", V2),
                                         ("DS", "m3_failover.v2.csv", "m3_failover_table.md", M3V2)):
    header = TABLE + (["alias_affected"] if model == "DS" else [])
    if not tables[model]:
        continue  # no VALID F32 shard of this model (yet): FALLBACK below
    WRITTEN.add(md_name)
    with open(os.path.join(OUT, md_name), "w") as f:
        f.write("| " + " | ".join(header) + " |\n")
        for i, (row, d) in enumerate(zip(tables[model], failover[model])):
            f.write("| " + " | ".join(str(v) for v in row) + " |\n")
            d["src_table"] = f"{rel(os.path.join(OUT, md_name))}:{i + 2}"
            d["alias_affected"] = "not_assessed"
    print("wrote", md_name, len(tables[model]), "rows")
    write(csv_name, schema, [{k: d.get(k, "") for k in schema} for d in failover[model]])
write("rejoin.csv", ["job", "model", "mode", "cycle", "kind", "added_ranks", "admission_generation", "join_gap_s",
                     "main_longest_gap_same_window_s", "install_s", "began_unix_ms", "ready_unix_ms", "ended_unix_ms",
                     "src_install", "src_join_gap"], rejoin)
write("r1_join_windows.csv", ["job", "kill_to_commit_s", "kill_to_release_s", "release_to_relaunch_s",
                              "relaunch_to_first_forward_s", "relaunch_to_rejoin_commit_s", "pause_s", "source"],
      windows)
write("r1_join_series.csv", ["job", "anchor", "t_s", "output_tok_s", "active_gpus", "in_flight",
                               "awaiting_first_token"], series)
write("r1_node_restore_memory.csv", list(memory[0]), memory)

# Main's warm restart and the open-loop timeline, when the digest measured them (aggregate_final.py's restart.csv,
# timeline.csv, timeline_kills.csv), in the chart schema of the pre-final files.
NAMES = {"R1": ("restart.csv", "timeline.csv", "timeline_kills.csv"),
         "DS": ("m3_restart.csv", "m3_timeline.csv", "m3_timeline_kills.csv")}
src = {k: os.path.join(FINAL, k + ".csv") for k in ("restart", "timeline", "timeline_kills", "timeline_runs")}
if os.path.exists(src["restart"]):
    restarts = rows(src["restart"])
    for model, (name, _, _) in NAMES.items():
        out = [dict(system="main_restart", mode_or_kind=r["mode"], job=f"{r['pack']} {r['shard']} {r['case']}", n=1,
                    seconds=r["kill_to_first_answer_minus_client_stop_s"], seconds_min="", seconds_max="",
                    down_s=r["down_s"], first_token_s=r["first_token_s"], definition=r["definition"],
                    source=f"{rel(src['restart'])}; {r['source']}") for r in restarts if r["model"] == model]
        if out:
            write(name, list(out[0]), out)
if os.path.exists(src["timeline"]):
    bins, kills, runs = rows(src["timeline"]), rows(src["timeline_kills"]), rows(src["timeline_runs"])
    for model, (_, tl, tk) in NAMES.items():
        if not any(r["model"] == model for r in runs):
            continue
        write(tl, ["kind", "bin_start_s", "bin_end_s", "served_tok_s_pct_of_pre_kill_mean",
                   "served_tok_s_pct_of_pre_kill_median", "n_kills", "source"],
              [{**{k: r[k] for k in ("kind", "bin_start_s", "bin_end_s", "served_tok_s_pct_of_pre_kill_mean",
                                     "served_tok_s_pct_of_pre_kill_median", "n_kills")}, "source": rel(src["timeline"])}
               for r in bins if r["model"] == model])
        write(tk, ["pack", "cycle", "kind", "victim", "baseline_tok_s", "min_bin_pct", "mean_post_pct",
                   "proportional_pct", "valid", "why", "source"],
              [{k: r[k] for k in ("pack", "cycle", "kind", "victim", "baseline_tok_s", "min_bin_pct", "mean_post_pct",
                                  "proportional_pct", "valid", "why", "source")} for r in kills if r["model"] == model])

# Main's warm-restart phases (restart_phases.csv, m3_restart_phases.csv), one block of 14 rows per restart case of the
# digest's restart.csv, in the schema and by the method of data/SOURCES.md "restart_phases.csv": every boundary is a
# stamp of the restart case's or the relaunch case's result.json, or a logged line of the relaunch's server.rank0.log;
# nothing is inferred. Chain: kill -> GPUs free -> launch -> rank 0 process start -> `executor_creation/model: done`
# second -> `executor_creation: done` second -> first `http_server_start: done` second -> first answer, so the
# segments sum to kill -> first answer (before the client stop is subtracted) by construction; the check below
# compares the sum of the written rows with the restart.csv value.
PHASE_COLS = ["job", "mode", "phase", "segment", "seconds", "resolution", "source"]
WARMUPS = ("attention_jit", "general", "autotuner", "cuda_graph_capture")


def json_line(path, key):
    """1-based line number of the one line of a result.json that holds "key":."""
    hits = grep(path, f'"{key}":')
    assert len(hits) == 1, (path, key, hits)
    return hits[0][0]


def restart_phase_rows(r, case_path, alias):
    """The 14 rows of one restart case (a restart.csv row r); case_path = the restart case's directory."""
    cdir = os.path.join(W, case_path)
    with open(os.path.join(cdir, "meta.json")) as f:
        rdir = os.path.join(os.path.dirname(cdir), json.load(f)["relaunch"])
    res, rres, log = (os.path.join(cdir, "result.json"), os.path.join(rdir, "result.json"),
                      os.path.join(rdir, "server.rank0.log"))
    with open(res) as f:
        res_j = json.load(f)
    with open(rres) as f:
        rres_j = json.load(f)
    kill, free = res_j["kills"][0]["kill_wall_s"], res_j["gpus_free_wall_s"]
    launch, answer = rres_j["launch_wall_s"], rres_j["first_token_wall_s"]
    s_res, s_rres, s_log = rel(res), rel(rres), rel(log)
    ln_kill, ln_free = json_line(res, "kill_wall_s"), json_line(res, "gpus_free_wall_s")
    ln_launch, ln_answer = json_line(rres, "launch_wall_s"), json_line(rres, "first_token_wall_s")
    ln_start, l_start = first(log, r"^WIDEEP_RANK_START rank 0 ")
    assert ln_start == 1, (log, ln_start)
    start = float(re.search(r" t=([\d.]+)$", l_start).group(1))
    ln_model, l_model = first(log, r"\[RANK 0\].*executor_creation/model: done in")
    ln_exec, l_exec = first(log, r"\[RANK 0\].*executor_creation: done, total=")
    ln_http, l_http = first(log, r"http_server_start: done")
    model_s, exec_s, http_s = log_second(l_model), log_second(l_exec), log_second(l_http)
    brk = {k: float(re.search(r"[|,] " + k + r"=([\d.]+)s", l_exec).group(1))
           for k in ("model", "profiling_kv_cache_allocation", "memory_profiling_and_capacity",
                     "final_kv_cache_allocation")}
    warm = {}
    for k in WARMUPS:
        hits = grep(log, r"\[RANK 0\].*\] " + k + r": done in [0-9.]+s$")
        assert len(hits) == 2, (log, k, hits)  # memory_profiling pass 1 and final_executor pass 2
        assert "purpose=memory_profiling" in hits[0][1] and "purpose=final_executor" in hits[1][1], (log, k)
        warm[k] = (round(sum(float(re.search(r"done in ([\d.]+)s$", h).group(1)) for _, h in hits), 1),
                   "; ".join(f"{s_log}:{n}" for n, _ in hits))
    pre = "1 kill -> relaunch", "2 process start + model load", \
        "3 KV estimation / autotune / warmup + CUDA graph capture", \
        "3b executor ready -> HTTP server up (serving frontends start and attach)", "4 server ready -> first answer"
    job = r["pack"].rsplit("-", 1)[1]
    kv = (brk["profiling_kv_cache_allocation"] + brk["memory_profiling_and_capacity"]
          + brk["final_kv_cache_allocation"])
    src_exec = f"{s_log}:{ln_exec}"
    seg = [(pre[0], "kill_to_gpus_free", free - kill, "stamp", f"{s_res}:{ln_free} gpus_free_wall_s - :{ln_kill} kill_wall_s"),
           (pre[0], "gpus_free_to_launch", launch - free, "stamp",
            f"{s_res}:{ln_free} gpus_free_wall_s; {s_rres}:{ln_launch} launch_wall_s"),
           (pre[1], "launch_to_rank0_process_start", start - launch, "stamp",
            f"{s_log}:{ln_start}; {s_rres}:{ln_launch} launch_wall_s"),
           (pre[1], "rank0_process_start_to_model_loaded", model_s - start, "log second (1 s)", f"{s_log}:{ln_model}"),
           (pre[1], "  of which executor_creation/model (weight load)", brk["model"], "logged duration", src_exec),
           (pre[2], "model_loaded_to_executor_ready", exec_s - model_s, "log second (1 s)", src_exec)]
    for k in WARMUPS:
        seg.append((pre[2], f"  of which {k} (both passes)", warm[k][0], "logged duration", warm[k][1]))
    seg += [(pre[2], "  of which KV estimation (profiling_kv_cache_allocation + memory_profiling_and_capacity + "
                     "final_kv_cache_allocation)", round(kv, 1), "logged duration", src_exec),
            (pre[3], "executor_ready_to_http_server_up", http_s - exec_s, "log second (1 s)", f"{s_log}:{ln_http}"),
            (pre[4], "http_server_up_to_first_answer", answer - http_s, "log second (1 s) to stamp",
             f"{s_rres}:{ln_answer} first_token_wall_s"),
            ("total", "kill_to_first_answer", answer - kill, "stamp",
             f"{s_rres}:{ln_answer} first_token_wall_s - {s_res}:{ln_kill} kill_wall_s")]
    out = [dict(job=job, mode=r["mode"], phase=p, segment=s, seconds=round(v, 3 if "logged" in res_ else 1),
                resolution=res_, source=src) for p, s, v, res_, src in seg]
    if alias:
        for row in out:
            row["alias_affected"] = "not_assessed"
    return out, answer - kill


if os.path.exists(src["restart"]):
    all_cases = {(c["pack"], c["shard"], c["case"]): c["path"]
                 for c in rows(os.path.join(FINAL, "all_cases.csv")) if c["arm"] == "main-restart"}
    for model, (name, _, _) in NAMES.items():
        phases, pcols = [], PHASE_COLS[:6] + (["alias_affected"] if model == "DS" else []) + PHASE_COLS[6:]
        for r in sorted((r for r in restarts if r["model"] == model),
                        key=lambda r: ("none", "offline", "online").index(r["mode"])):
            block, k2fa = restart_phase_rows(r, all_cases[(r["pack"], r["shard"], r["case"])], model == "DS")
            segs = [b for b in block if b["phase"] != "total" and not b["segment"].startswith("  of which")]
            total = next(b for b in block if b["phase"] == "total")["seconds"]
            csv_total = float(r["kill_to_first_answer_s"])
            tot_sum = sum(b["seconds"] for b in segs)
            print(f"RESTART_PHASES_CHECK {model} {r['mode']}: segments sum {tot_sum:.1f} s, total row {total:.1f} s, "
                  f"restart.csv kill->first answer {csv_total:.3f} s (client stop {float(r['client_stop_s']):.3f} s, "
                  f"adjusted {float(r['kill_to_first_answer_minus_client_stop_s']):.3f} s)")
            assert abs(k2fa - csv_total) < 1e-3 and abs(tot_sum - csv_total) < 0.5, (model, r["mode"], tot_sum, csv_total)
            phases += block
        if phases:
            write("restart_phases.csv" if model == "R1" else "m3_restart_phases.csv", pcols, phases)

# Every chart input this suite did not build comes from design/data, listed in FALLBACK.txt.
if OUT != HERE:
    CHART_INPUTS = ("healthy.csv", "m3_healthy.csv", "failover.v2.csv", "m3_failover.v2.csv", "r1_failover_table.md",
                    "m3_failover_table.md", "rejoin.csv", "r1_join_windows.csv", "r1_join_series.csv",
                    "r1_node_restore_memory.csv", "restart.csv", "m3_restart.csv", "restart_phases.csv",
                    "m3_restart_phases.csv", "timeline.csv", "m3_timeline.csv", "timeline_kills.csv",
                    "m3_timeline_kills.csv")
    # What each design/data input holds and where it comes from (data/SOURCES.md).
    M3, FINAL1 = "MiniMax-M3.1-Flash", "final benchmark (FT b286618dd9)"
    PRE = "pre-final suite, not re-measured"
    PRE_M3 = PRE + ", earlier MiniMax model"
    ORIGIN = {"healthy.csv": ("DeepSeek-R1 healthy pairs", FINAL1), "m3_healthy.csv": (f"{M3} healthy pairs", FINAL1),
              "failover.v2.csv": ("DeepSeek-R1 failovers", FINAL1), "m3_failover.v2.csv": (f"{M3} failovers", FINAL1),
              "r1_failover_table.md": ("DeepSeek-R1 failovers", FINAL1),
              "m3_failover_table.md": (f"{M3} failovers", FINAL1), "rejoin.csv": ("DeepSeek-R1 rejoins", FINAL1),
              "r1_join_windows.csv": ("DeepSeek-R1 rejoins", FINAL1),
              "r1_join_series.csv": ("DeepSeek-R1 rejoins", FINAL1),
              "r1_node_restore_memory.csv": ("DeepSeek-R1 restore memory", FINAL1),
              "restart.csv": ("DeepSeek-R1 main restart", PRE), "m3_restart.csv": (f"{M3} panel's main restart", PRE_M3),
              "restart_phases.csv": ("DeepSeek-R1 main restart phases", PRE),
              "m3_restart_phases.csv": (f"{M3} panel's main restart phases", PRE_M3),
              "timeline.csv": ("DeepSeek-R1 open-loop timeline", PRE),
              "m3_timeline.csv": (f"{M3} panel's open-loop timeline", PRE_M3),
              "timeline_kills.csv": ("DeepSeek-R1 open-loop timeline", PRE),
              "m3_timeline_kills.csv": (f"{M3} panel's open-loop timeline", PRE_M3)}
    with open(os.path.join(OUT, "SUITE.json"), "w") as f:
        json.dump(dict(suite=SUITE, label=LABEL, models={"r1": "DeepSeek-R1", "m3": M3}), f, indent=1)
    with open(os.path.join(OUT, "FALLBACK.txt"), "w") as f:
        f.write(f"Chart inputs not built from {rel(FINAL)} (copied from {rel(HERE)}):\n")
        if all(name in WRITTEN for name in CHART_INPUTS):
            f.write("none\n")
        for name in CHART_INPUTS:
            if name in WRITTEN:
                continue
            shutil.copy(os.path.join(HERE, name), os.path.join(OUT, name))
            f.write("\t".join((name, *ORIGIN[name])) + "\n")
            print("FALLBACK", name, "from", rel(HERE))
