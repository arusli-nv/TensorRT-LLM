#!/usr/bin/python3
"""Aggregate the final2 WideEP FT benchmark packs (FT 3306c2bc75, main from logs/freeze-final2/install.env) into
FINAL_NUMBERS.md + CSVs.

Stdlib only. Reads shard.json, verdicts*.txt, result.json, status.jsonl (membership transactions), bench/<row>.json,
bench/loss-load.stamps.json and <case>/open_loop_timeline.json; never server logs. Runs the restart packs' own
readouts (harness/final/readout_restart.py, readout_restart_loss.py) with their output in this directory. Every
number in FINAL_NUMBERS.md is printed from a CSV row. Writes only next to this script (FINAL_NUMBERS.md, *.csv,
*.json, run.log). A pack whose directory or verdicts.txt is missing is listed as pending and skipped; it is picked
up on the next run once both exist.
Usage: /usr/bin/python3 aggregate_final.py

Methods (also stated in the md):
- ratio cells: `n median [min..max]` over paired rows (same bench label, arm case vs main case of the same shard).
- max ITL: largest inter-token latency within one loss-load request (gap between consecutive token stamps of the
  same request, not the gap between served tokens of all requests) whose interval overlaps [kill-5 s, kill+400 s]
  (stamps: start+ttft, then cumulative itl).
- degraded window (as final-digest/degraded/degraded.py): [last removal commit + 10 s, first admission began - 2 s]
  from status.jsonl committed transactions; tokens from loss-load stamps weighted output_tokens / stamps per request.
- restored window: [admission ended + 10 s, loss-load stop - 2 s], same stream.
- per-request TPOT = (e2el - ttft) / (output_len - 1) from the bench json arrays (e2els, ttfts, output_lens),
  ok requests only; window requests = first token >= lo and end <= hi (stamps start/end, same index).
- main restart (pre-registered): kill -> first answer minus client_stop_s = relaunch result.json first_token_wall_s
  - the restart case's kills[0].kill_wall_s - readout_restart_loss.py client_stop_s; down_s and first_token_s from
  readout_restart.py beside it.
- open-loop timeline: readout_open_loop_timeline.py's open_loop_timeline.json (written by the job with --rule1
  "harness=ok client=ok"); per kind, the per-bin mean (median) of `pct` over the valid windows of every run of a
  model (the readout's per-kind rule, pooled over same-seed re-runs).
"""
import csv
import glob
import hashlib
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys

W = "/lustre/fs1/portfolios/coreai/projects/coreai_comparch_trtllm/users/arusli/src/TensorRT-LLM/.wideep-ft-runs/claude"
LOGS = W + "/logs"
DIG = LOGS + "/final-digest"
OUT = DIG + "/final2"
FT_SHA = "3306c2bc75"
with open(LOGS + "/freeze-final2/install.env") as _f:
    _env = dict(line.strip().split("=", 1) for line in _f if re.match(r"^[A-Z_]+=", line))
assert _env["FT_SHA"].startswith(FT_SHA), _env["FT_SHA"]
MAIN_SHA = _env["MAIN_SHA"][:10]

PACKS = [
    # (pack dir, model, kind of pack); append more packs here
    ("pack-R1-FINAL-9403565", "R1", "final"),
    ("pack-DS-FINAL-9403566", "DS", "final"),
    ("pack-REG-9403607", "R1+DS", "regimes"),
    ("pack-HT-OA-9403608", "R1+DS", "healthy-tight + offab"),
    ("pack-GSM-S-9403606", "R1+DS", "gsm + stress"),
    ("pack-W3-R1.G.0-9407015", "R1", "gsm-retry"),
    ("pack-DEP32S-9403609", "R1", "dep32"),
    ("pack-RESTART-TIMELINE-9404835", "R1+DS", "restart + timeline"),
    ("pack-RT-R1-RERUN-9406030", "R1", "timeline-rerun"),
    ("pack-HANGPROBE2-9403567", "R1", "diagnostic"),
    ("pack-HANGPROBE3-9404297", "R1", "diagnostic"),
    ("pack-RR-9353988", "R1", "restart (crash shards)"),
]
# packs of which only the listed shards are in scope (the other shards of the pack are not read or counted)
PACK_SHARDS = {"pack-RR-9353988": {"R1.R.crash.offline", "R1.R.crash.online"}}
# verdict files per pack, later files override earlier ones
VERDICT_FILES = ("verdicts.txt", "verdicts-rejudged.txt", "verdicts-recomputed.txt")
# shards reported although their verdict is INVALID (marked, never pooled)
REPORT_MARKED = {}
# INVALID shards whose re-run in another pack replaces them
SUPERSEDED = {("pack-GSM-S-9403606", "R1.G.0"): "re-run in pack-W3-R1.G.0-9407015"}
DIAGNOSTIC_PACKS = {"pack-HANGPROBE2-9403567", "pack-HANGPROBE3-9404297"}
DEP32_PACKS = {"pack-DEP32S-9403609"}  # world 32: own table, never pooled with the DEP16 shards
GSM_MD = DIG + "/gsm-s-9403606.md"
ITL_WINDOW = (-5.0, 400.0)
SKIP, TAIL = 10.0, 2.0
# DESIGN.md:583 "rejoin pause on survivors < 3 s"; judged as <= 3.0 s by readout_external_join.py:48,151 in
# tools/final (the FINAL packs' own copy only reports the pause, harness/final/readout_external_join.py:72,539).
REJOIN_PAUSE_BOUND_S = 3.0
NAN = float("nan")
LOG = open(OUT + "/run.log", "w")
warnings = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


def warn(msg):
    warnings.append(msg)
    log("WARN", msg)


def jload(p):
    with open(p) as f:
        return json.load(f)


def isnan(x):
    return isinstance(x, float) and math.isnan(x)


def ratio(a, b):
    return NAN if a is None or b is None or isnan(a) or isnan(b) or not b else a / b


def dt(a, b):
    return NAN if a is None or b is None else a - b


def stats(vals):
    v = [x for x in vals if x is not None and not isnan(x)]
    if not v:
        return 0, NAN, NAN, NAN
    return len(v), statistics.median(v), min(v), max(v)


def r6(x):
    if x is None or isnan(x):
        return ""
    return round(x, 6) if isinstance(x, float) else x


def fmt(x, nd=4):
    if x is None or x == "" or isnan(x):
        return "n/a"
    if isinstance(x, str):
        try:
            x = float(x) if "." in x or "e" in x else int(x)
        except ValueError:
            return x
    if isinstance(x, float):
        return ("%." + str(nd) + "g") % x
    return str(x)


def cellr(r, p, nd=4):
    """`n median [min..max]` from a CSV row's <p>_n/_med/_min/_max fields."""
    if not r.get(p + "_n"):
        return "n=0"
    return "n=%s %s [%s..%s]" % (r[p + "_n"], fmt(r[p + "_med"], nd), fmt(r[p + "_min"], nd), fmt(r[p + "_max"], nd))


def put_stats(row, p, vals):
    n, med, lo, hi = stats(vals)
    row.update({p + "_n": n, p + "_med": r6(med), p + "_min": r6(lo), p + "_max": r6(hi)})


# ------------------------------------------------------------------ bench readers
_scal = {}
SCALARS = ("output_throughput", "mean_tpot_ms", "user_throughput", "completed", "mean_ttft_ms",
           "mean_avg_decoded_tokens_per_iter")


def scal(path):
    """Top-level scalars of a bench json without parsing its per-request arrays (escaped quotes inside strings
    cannot match the unescaped key pattern)."""
    if path in _scal:
        return _scal[path]
    if not os.path.exists(path):
        _scal[path] = None
        return None
    with open(path, "rb") as f:
        data = f.read()
    out = {}
    for k in SCALARS:
        key, m, i = b'"' + k.encode() + b'": ', [], 0
        while True:
            i = data.find(key, i)
            if i < 0:
                break
            if data[i - 1:i] != b"\\":
                m.append(re.match(rb"-?[0-9.eE+-]+|null", data[i + len(key):i + len(key) + 40]).group(0))
            i += len(key)
        if len(m) != 1:
            warn("%s: %d matches for %s" % (path, len(m), k))
            out[k] = None
            continue
        out[k] = None if m[0] == b"null" else float(m[0])
    _scal[path] = out
    return out


def per_request(path):
    """(e2els, ttfts, output_lens, errors) of a bench json."""
    b = jload(path)
    out = (b.get("e2els") or [], b.get("ttfts") or [], b.get("output_lens") or [], b.get("errors") or [])
    del b
    return out


def tpot_list(arrs, idx=None):
    e, t, o, err = arrs
    v = []
    for i in (range(len(e)) if idx is None else idx):
        if err[i] or o[i] is None or o[i] < 2 or e[i] is None or t[i] is None:
            continue
        v.append(1000.0 * (e[i] - t[i]) / (o[i] - 1))
    return v


# ------------------------------------------------------------------ verdicts and removals
def parse_verdicts(pack):
    out = {}
    for name in VERDICT_FILES:
        p = "%s/%s/%s" % (LOGS, pack, name)
        if not os.path.exists(p):
            continue
        with open(p) as f:
            for line in f:
                m = re.match(r"VERDICT shard=(\S+)\s+(.*)", line.strip())
                if m:
                    out[m.group(1)] = (m.group(2), name)
    return out


def vstatus(text):
    for s in ("VALID", "INVALID", "FAIL"):
        if text.startswith(s):
            return s
    return "MISSING"


CASE_RE = re.compile(r"^(\d+)-(none|offline|online)-(.+?)(?:-(\d))?$")
ARMS = {"main": "main", "main-staticlb": "main+staticlb", "ft": "fton", "ftoff": "ftoff", "ft-reuse": "fton-reuse",
        "gsm8k-main": "main", "gsm8k-ft": "fton", "main-reuse": "main-reuse", "ft-kvtight": "fton-kvtight",
        "timeline": "timeline", "main-restart": "main-restart", "main-restart-relaunch": "main-relaunch"}
# arms with their own sections (restart, timeline): no failover metrics from the generic loss-load path
OWN_SECTION_ARMS = ("timeline", "main-restart", "main-relaunch")

# ------------------------------------------------------------------ collect shards and cases
shards, cases, pending = [], [], []
for pack, pmodel, pkind in PACKS:
    if not os.path.exists("%s/%s/verdicts.txt" % (LOGS, pack)):
        pending.append(pack)
        log("pending (no verdicts.txt yet):", pack)
        continue
    verd = parse_verdicts(pack)
    for sdir in sorted(glob.glob("%s/%s/s[0-9]*" % (LOGS, pack)), key=lambda s: int(s.rsplit("s", 1)[1])):
        try:
            sh = jload(sdir + "/shard.json")
        except (OSError, ValueError) as e:
            warn("%s/shard.json: %s" % (sdir, e))
            continue
        sid, slot = sh["id"], os.path.basename(sdir)
        if pack in PACK_SHARDS and sid not in PACK_SHARDS[pack]:
            continue
        vtext, vsrc = verd.get(sid) or verd.get(slot) or ("MISSING", "")
        st = vstatus(vtext)
        stype = sid.split(".")[1]  # P, F32, F128, B, S, G, OA, HT, HP2, DEP32S, T, R (final-plan/gen.py)
        smodel = sid.split(".")[0] if sid.split(".")[0] in ("R1", "DS") else "R1+DS"
        srow = dict(pack=pack, pack_kind=pkind, model=smodel, shard=sid, slot=slot, type=stype,
                    kind=sh.get("kind") or "", status=st, verdict_src=vsrc, verdict=vtext,
                    marked=REPORT_MARKED.get((pack, sid), "") or SUPERSEDED.get((pack, sid), ""), cases=0)
        shards.append(srow)
        for cdir in sorted(glob.glob(sdir + "/g0/[0-9]*")):
            cname = os.path.basename(cdir)
            m = CASE_RE.match(cname)
            if not m or m.group(3) not in ARMS:
                warn("%s: unknown case name" % cdir)
                continue
            srow["cases"] += 1
            res = None
            if os.path.exists(cdir + "/result.json"):
                try:
                    res = jload(cdir + "/result.json")
                except (OSError, ValueError) as e:
                    warn("%s/result.json: %s" % (cdir, e))
            cases.append(dict(pack=pack, model=srow["model"], shard=sid, slot=slot, type=stype, kind=srow["kind"],
                              shard_status=st, mode=m.group(2), arm=ARMS[m.group(3)],
                              launch=int(m.group(4)) if m.group(4) else "", order=int(m.group(1)), case=cname,
                              path=cdir, res=res, state=(res or {}).get("state", "NO_RESULT"), d={}))
log("shards", len(shards), "cases", len(cases))

# removal check over every FT case
ftc = [c for c in cases if c["arm"].startswith("fton") and c["res"] is not None]
rc = subprocess.run(["/usr/bin/python3", W + "/tools/removal_check.py"] + [c["path"] for c in ftc],
                    capture_output=True, text=True)
rem = {}
for line in rc.stdout.splitlines():
    m = re.match(r"REMOVALS (\S+) (ok|FAIL: .*)$", line)
    if m:
        rem[m.group(1)] = m.group(2)
    else:
        warn("removal_check line not parsed: " + line)
ftp = {c["path"] for c in ftc}
for c in cases:
    c["removal"] = rem.get(c["path"], "") if c["path"] in ftp else ""
    if c["path"] in ftp and not c["removal"]:
        warn("%s: removal_check printed nothing (no status.jsonl?)" % c["path"])
    if c["shard_status"] != "VALID":
        c["status"] = c["shard_status"]
    elif c["removal"].startswith("FAIL"):
        c["status"] = "FAIL"
    else:
        c["status"] = "VALID"
log("removal_check:", sum(v == "ok" for v in rem.values()), "ok,", sum(v != "ok" for v in rem.values()), "FAIL")


# ------------------------------------------------------------------ per-case fields
def row_of(res, label):
    return next((r for r in res.get("rows", []) if r["label"] == label), None)


def txs(case):
    out, act = {}, []
    with open(case + "/status.jsonl") as f:
        for line in f:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            b = d.get("body") or {}
            tx = b.get("last_transaction")
            if tx and tx.get("outcome") == "COMMITTED":
                out[tx["generation"]] = tx
            act.append((d["t"], len(b.get("active_ranks", []))))
    return sorted(out.values(), key=lambda x: x["generation"]), act


def rejoin_events(c, ad):
    """One row per rejoin: a COMMITTED admission of the lost ranks (status.jsonl last_transaction).

    install_s = ended - began = the survivors' full pause, from the PROPOSE of the admission to its COMMIT (the same
    interval as the harness's EXTERNAL_JOIN_REPORT pause and the logs' TransactionSummary).
    """
    return [dict(model=c["model"], shard=c["shard"], case=c["case"], kind=c["kind"], mode=c["mode"], event=i,
                 admission_generation=t["generation"], added_ranks=";".join(map(str, t["added_ranks"])),
                 install_s=round((t["ended_unix_ms"] - t["began_unix_ms"]) / 1000, 3),
                 propose_to_ready_ms=round(t["ready_unix_ms"] - t["began_unix_ms"], 1),
                 ready_to_installed_ms=round(t["ended_unix_ms"] - t["ready_unix_ms"], 1),
                 within_bound=int((t["ended_unix_ms"] - t["began_unix_ms"]) / 1000 <= REJOIN_PAUSE_BOUND_S),
                 began_unix_ms=t["began_unix_ms"], ready_unix_ms=t["ready_unix_ms"], ended_unix_ms=t["ended_unix_ms"],
                 source=c["path"].replace(W + "/", "") + "/status.jsonl (last_transaction)")
            for i, t in enumerate(ad)]


def max_itl(stamps, lo_t, hi_t):
    best, best_at, nfail = 0.0, None, 0
    for q in stamps["requests"]:
        if not q.get("ok"):
            nfail += 1
        if q.get("ttft") is None:
            continue
        t = q["start"] + q["ttft"]
        for d in q["itl"]:
            n = t + d
            if n >= lo_t and t <= hi_t and d > best:
                best, best_at = d, t
            t = n
    return best, best_at, nfail


def rate(stamps, lo, hi):
    reqs = stamps["requests"]
    mw = statistics.mean(q["output_tokens"] / (len(q["itl"]) + 1) for q in reqs if q["ok"] and q["output_tokens"])
    tot = 0.0
    for q in reqs:
        if q.get("ttft") is None:
            continue
        w, t = (q["output_tokens"] / (len(q["itl"]) + 1)) if q["output_tokens"] else mw, q["start"] + q["ttft"]
        for d in [0.0] + q["itl"]:
            t += d
            tot += w * (lo <= t <= hi)
    return tot / (hi - lo)


def window_idx(stamps, lo, hi):
    return [i for i, q in enumerate(stamps["requests"]) if q.get("ok") and q.get("ttft") is not None
            and q["start"] + q["ttft"] >= lo and q.get("end") is not None and q["end"] <= hi]


_ref_tpot = {}


def ref_tpot(path):
    if path not in _ref_tpot:
        v = tpot_list(per_request(path)) if os.path.exists(path) else []
        _ref_tpot[path] = (statistics.mean(v) if v else NAN, len(v))
    return _ref_tpot[path]


def window_metrics(d, p, stamps, arrs, lo, hi, act, before_thr, before_tpot):
    d[p + "_lo"], d[p + "_hi"], d[p + "_s"] = r6(lo), r6(hi), r6(hi - lo)
    if hi - lo <= 0:
        warn("%s window empty" % p)
        return
    thr = rate(stamps, lo, hi)
    n = [x for t, x in act if lo <= t <= hi]
    idx = window_idx(stamps, lo, hi)
    tp = tpot_list(arrs, idx)
    d[p + "_active_gpus"] = min(n) if n else ""
    d[p + "_thr"] = r6(thr)
    d[p + "_thr_ratio"] = r6(ratio(thr, before_thr))
    d[p + "_tpot_req_n"] = len(tp)
    d[p + "_tpot_ms"] = r6(statistics.mean(tp) if tp else NAN)
    d[p + "_tpot_ratio"] = r6(ratio(statistics.mean(tp) if tp else NAN, before_tpot))


for c in cases:
    res, d, cp = c["res"], c["d"], c["path"]
    if res is None:
        continue
    for r in res.get("rows", []):
        lab = r["label"]
        if re.match(r"^(before|after)\.\d+-l\d+$", lab):
            s = scal("%s/bench/%s.json" % (cp, lab))
            if s:
                d["thr_" + lab] = s["output_throughput"]
                d["tpot_" + lab] = s["mean_tpot_ms"]
                d["user_" + lab] = s["user_throughput"]
                d["gpus_" + lab] = r.get("gpus")
            d["failed_" + lab] = r.get("failed_requests")
    if c["shard_status"] != "VALID" and (c["pack"], c["shard"]) not in REPORT_MARKED \
            and c["pack"] not in DIAGNOSTIC_PACKS | DEP32_PACKS:
        continue  # INVALID/FAIL shards: listed only, no failover metrics
    if c["arm"] in OWN_SECTION_ARMS:
        continue
    ll = row_of(res, "loss-load")
    kills = res.get("kills") or []
    cyc = res.get("cycles") or []
    if not ll or not kills:
        continue
    d["n_kills"] = len(kills)
    kill0 = kills[0]["kill_wall_s"]
    c0 = cyc[0] if cyc else {}
    d["victims"] = " ".join(";".join(str(x) for x in k.get("ranks", [])) for k in kills)
    d["detect_s"] = r6(dt(c0.get("degraded_seen_unix"), kill0))
    d["commit_seen_s"] = r6(dt(c0.get("committed_seen_unix"), kill0))
    d["release_after_kill_s"] = r6(dt(res.get("release_wall_s"), kill0))
    d["rejoin_after_kill_s"] = r6(dt(res.get("rejoined_seen_wall_s"), kill0))
    d["rejoin_after_release_s"] = r6(dt(res.get("rejoined_seen_wall_s"), res.get("release_wall_s")))
    d["failed_requests"] = ll.get("failed_requests")
    d["loss_load_per_gpu"] = ll.get("load_per_gpu")
    load = "l%d" % ll["load_per_gpu"]
    log("loading loss-load", cp.replace(LOGS + "/", ""))
    stamps = jload(cp + "/bench/loss-load.stamps.json")
    arrs = per_request(cp + "/bench/loss-load.json")
    if len(arrs[1]) != len(stamps["requests"]):
        warn("%s: bench json has %d requests, stamps %d" % (cp, len(arrs[1]), len(stamps["requests"])))
    else:
        bad = sum(1 for q, t in zip(stamps["requests"], arrs[1])
                  if q.get("ttft") is not None and t is not None and abs(q["ttft"] - t) > 1e-6)
        if bad:
            warn("%s: %d requests with stamps ttft != bench ttft (index alignment)" % (cp, bad))
    g, gat, nfail = max_itl(stamps, kill0 + ITL_WINDOW[0], kills[-1]["kill_wall_s"] + ITL_WINDOW[1])
    d["max_itl_s"], d["max_itl_at_s"], d["failed_stamps"] = r6(g), r6(dt(gat, kill0)), nfail
    if d["failed_requests"] is not None and d["failed_requests"] != nfail:
        warn("%s: failed_requests row %s != stamps %s" % (cp, d["failed_requests"], nfail))
    tx, act = txs(cp)
    rm = [t for t in tx if t["removed_ranks"]]
    ad = [t for t in tx if t["added_ranks"] and rm and t["generation"] > rm[0]["generation"]]
    d["transactions"] = " ".join("g%d:-%s+%s" % (t["generation"], ";".join(map(str, t["removed_ranks"])),
                                                  ";".join(map(str, t["added_ranks"]))) for t in tx)
    if not rm:
        warn("%s: no removal transaction" % cp)
        continue
    d["commit_tx_s"] = r6(rm[0]["ended_unix_ms"] / 1000 - kill0)
    c["rejoin"] = rejoin_events(c, ad)
    bthr, btp_path = d.get("thr_before.0-" + load), "%s/bench/before.0-%s.json" % (cp, load)
    btp, btp_n = ref_tpot(btp_path)
    d["ref_row"], d["ref_thr"], d["ref_tpot_req_ms"], d["ref_tpot_req_n"] = "before.0-" + load, bthr, r6(btp), btp_n
    pre_add = [t for t in rm if not ad or t["generation"] < ad[0]["generation"]]
    if c["type"] == "S" and len(pre_add) >= 2:  # cascade: N-1 and N-2 windows
        window_metrics(d, "deg1", stamps, arrs, pre_add[0]["ended_unix_ms"] / 1000 + SKIP,
                       pre_add[1]["began_unix_ms"] / 1000 - TAIL, act, bthr, btp)
        d["commit2_tx_s"] = r6(pre_add[1]["ended_unix_ms"] / 1000 - kills[1]["kill_wall_s"])
        d["detect2_s"] = r6(dt(cyc[1].get("degraded_seen_unix"), kills[1]["kill_wall_s"])) if len(cyc) > 1 else ""
        g2, _, _ = max_itl(stamps, kills[1]["kill_wall_s"] + ITL_WINDOW[0], kills[1]["kill_wall_s"] + ITL_WINDOW[1])
        g1, _, _ = max_itl(stamps, kill0 + ITL_WINDOW[0], kills[1]["kill_wall_s"] + ITL_WINDOW[0])
        d["max_itl1_s"], d["max_itl2_s"] = r6(g1), r6(g2)
    commit = max(t["ended_unix_ms"] for t in pre_add) / 1000
    hi = (ad[0]["began_unix_ms"] / 1000 - TAIL) if ad else ll["end_wall_s"]
    window_metrics(d, "deg", stamps, arrs, commit + SKIP, hi, act, bthr, btp)
    if ad:
        window_metrics(d, "rest", stamps, arrs, ad[0]["ended_unix_ms"] / 1000 + SKIP,
                       res["loss_load_stop_wall_s"] - TAIL, act, bthr, btp)
    d["post_pre_thr"] = r6(ratio(d.get("thr_after.0-" + load), bthr))
    d["post_pre_tpot"] = r6(ratio(d.get("tpot_after.0-" + load), d.get("tpot_before.0-" + load)))
    del stamps, arrs

# ------------------------------------------------------------------ helpers over cases
by_shard = {}
for c in cases:
    by_shard.setdefault((c["pack"], c["shard"]), []).append(c)


def sib(c, arm, launch=None):
    return [x for x in by_shard[(c["pack"], c["shard"])] if x["arm"] == arm and (launch is None or x["launch"] == launch)]


def before_labels(c, load):
    return sorted(k[4:] for k in c["d"] if k.startswith("thr_before.") and k.endswith("-" + load))


LOADS = ("l1", "l32", "l128")


def write_csv(name, rows, cols=None):
    if not rows:
        warn("%s: no rows" % name)
        return
    if cols is None:
        cols = []
        for r in rows:
            cols += [k for k in r if k not in cols]
    with open(OUT + "/" + name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r6(v) if isinstance(v, float) else v for k, v in r.items()})
    log("wrote", name, len(rows), "rows")


# ------------------------------------------------------------------ (a) healthy
COMPS = (("FT-on / main", "fton", "main"), ("FT-on / main+staticlb", "fton", "main+staticlb"),
         ("main+staticlb / main", "main+staticlb", "main"), ("FT-off / main", "ftoff", "main"))
final_packs = [p for p, m, k in PACKS if k == "final" and p not in pending]
healthy = []
for model in ("R1", "DS"):
    for label, arm, ref in COMPS:
        for stype in ("P", "F32"):
            for mode in ("none", "offline", "online"):
                for load in LOADS:
                    thr, tp, sh, packs = [], [], set(), set()
                    for c in cases:
                        if (c["pack"] not in final_packs or c["model"] != model or c["type"] != stype
                                or c["arm"] != arm or c["mode"] != mode or c["status"] != "VALID"):
                            continue
                        mn = sib(c, ref)
                        if len(mn) != 1:
                            continue
                        for lab in before_labels(c, load):
                            b = mn[0]["d"]
                            if "thr_" + lab not in b:
                                continue
                            thr.append(ratio(c["d"]["thr_" + lab], b["thr_" + lab]))
                            tp.append(ratio(c["d"]["tpot_" + lab], b["tpot_" + lab]))
                            sh.add(c["shard"])
                            packs.add(c["pack"])
                    if not thr:
                        continue
                    r = dict(model=model, comparison=label, source_type=stype, mode=mode, load=load,
                             shards=len(sh), method="paired before.k rows, same shard", packs=" ".join(sorted(packs)))
                    put_stats(r, "thr_ratio", thr)
                    put_stats(r, "tpot_ratio", tp)
                    healthy.append(r)
write_csv("healthy.csv", healthy)

pareto = []
for model in ("R1", "DS"):
    for arm, name in (("main", "M0 main"), ("main+staticlb", "M1 main+staticlb"), ("fton", "F1 FT on")):
        for load in LOADS:
            tg, tu, tt, packs = [], [], [], set()
            for c in cases:
                if c["pack"] in final_packs and c["model"] == model and c["type"] == "P" and c["arm"] == arm \
                        and c["status"] == "VALID":
                    for lab in before_labels(c, load):
                        tg.append(ratio(c["d"]["thr_" + lab], c["d"]["gpus_" + lab]))
                        tu.append(c["d"]["user_" + lab])
                        tt.append(c["d"]["tpot_" + lab])
                        packs.add(c["pack"])
            if tg:
                r = dict(model=model, arm=name, load=load, conc_per_gpu=int(load[1:]),
                         method="P shards, every before.k row", packs=" ".join(sorted(packs)))
                put_stats(r, "tok_s_gpu", tg)
                put_stats(r, "tok_s_user", tu)
                put_stats(r, "mean_tpot_ms", tt)
                pareto.append(r)
write_csv("pareto.csv", pareto)

# ------------------------------------------------------------------ (b) failover
FAILOVER_KEYS = ("max_itl_s", "detect_s", "commit_seen_s", "commit_tx_s", "failed_requests", "deg_thr_ratio",
                 "deg_tpot_ratio", "rest_thr_ratio", "rest_tpot_ratio", "post_pre_thr", "rejoin_after_kill_s",
                 "rejoin_after_release_s")
failover = []
for model in ("R1", "DS"):
    for kind in ("crash", "hang", "node"):
        for mode in ("none", "offline", "online"):
            sel = [c for c in cases if c["pack"] in final_packs and c["model"] == model and c["type"] == "F32"
                   and c["kind"] == kind and c["mode"] == mode and c["arm"] == "fton" and c["status"] == "VALID"]
            if not sel:
                continue
            r = dict(model=model, kind=kind, mode=mode, shards=len(sel), ref_row=sel[0]["d"].get("ref_row"),
                     loss_load_per_gpu=sel[0]["d"].get("loss_load_per_gpu"),
                     method="per FT-on case; ratios vs ref_row of the same case",
                     packs=" ".join(sorted({c["pack"] for c in sel})), cases=" ".join(c["shard"] for c in sel))
            for k in FAILOVER_KEYS:
                put_stats(r, k, [c["d"].get(k) for c in sel if c["d"].get(k) not in ("", None)])
            failover.append(r)
    for kind in ("crash", "hang", "node"):  # pooled over the 3 modes
        sel = [c for c in cases if c["pack"] in final_packs and c["model"] == model and c["type"] == "F32"
               and c["kind"] == kind and c["arm"] == "fton" and c["status"] == "VALID"]
        if sel:
            r = dict(model=model, kind=kind, mode="pooled", shards=len(sel), ref_row=sel[0]["d"].get("ref_row"),
                     loss_load_per_gpu=sel[0]["d"].get("loss_load_per_gpu"),
                     method="per FT-on case; ratios vs ref_row of the same case",
                     packs=" ".join(sorted({c["pack"] for c in sel})), cases=" ".join(c["shard"] for c in sel))
            for k in FAILOVER_KEYS:
                put_stats(r, k, [c["d"].get(k) for c in sel if c["d"].get(k) not in ("", None)])
            failover.append(r)
write_csv("failover.csv", failover)

# rejoin pause per rejoin event, FT-on F32 cases of the FINAL packs (all kinds, all modes, R1 and DS)
rejoin = [e for c in cases if c["pack"] in final_packs and c["type"] == "F32" and c["arm"] == "fton"
          and c["status"] == "VALID" for e in c.get("rejoin", [])]
for c in cases:
    if c["pack"] in final_packs and c["type"] == "F32" and c["arm"] == "fton" and c["status"] == "VALID" \
            and not c.get("rejoin"):
        warn("%s: no rejoin (admission) transaction in status.jsonl" % c["shard"])
write_csv("rejoin.csv", rejoin)

# ------------------------------------------------------------------ (c) regimes, per case
REG_KEYS = ("max_itl_s", "commit_tx_s", "failed_requests", "deg_thr_ratio", "deg_tpot_ratio", "rest_thr_ratio",
            "post_pre_thr", "ref_row")
regimes = []
for c in cases:
    if c["type"] not in ("B", "F128") or c["status"] == "INVALID":
        continue
    if c["type"] == "F128" and c["arm"] != "fton":
        continue
    r = dict(model=c["model"], regime="block_reuse=" + ("true" if c["arm"] == "fton-reuse" else "false")
             if c["type"] == "B" else "saturated l128 node loss", pack=c["pack"], shard=c["shard"], case=c["case"],
             status=c["status"], reason=c["removal"] if c["removal"].startswith("FAIL") else "")
    r.update({k: c["d"].get(k, "") for k in REG_KEYS})
    regimes.append(r)
write_csv("regimes.csv", regimes)

# ------------------------------------------------------------------ (d) OFFAB / HEALTHY-TIGHT paired ratios
paired = []
for (pack, sid), cs in by_shard.items():
    if cs[0]["type"] not in ("OA", "HT"):
        continue
    arm, ref = ("ftoff", "main") if cs[0]["type"] == "OA" else ("fton", "main+staticlb")
    ran = sorted([c for c in cs if c["state"] == "DONE"], key=lambda c: c["launch"])
    order = "".join("F" if c["arm"] == arm else "M" for c in sorted(cs, key=lambda c: c["launch"]))
    for load in LOADS:
        lab = "before.0-" + load
        a = [c["d"]["thr_" + lab] for c in ran if c["arm"] == arm and "thr_" + lab in c["d"]]
        b = [c["d"]["thr_" + lab] for c in ran if c["arm"] == ref and "thr_" + lab in c["d"]]
        at = [c["d"]["tpot_" + lab] for c in ran if c["arm"] == arm and "tpot_" + lab in c["d"]]
        bt = [c["d"]["tpot_" + lab] for c in ran if c["arm"] == ref and "tpot_" + lab in c["d"]]
        if not a or not b:
            continue
        thr = ratio(statistics.mean(a), statistics.mean(b))
        paired.append(dict(pack=pack, shard=sid, slot=cs[0]["slot"], model=cs[0]["model"],
                           comparison="FT-off / main" if arm == "ftoff" else "FT-on / main+staticlb",
                           order=order, launches_ran=len(ran), shard_status=cs[0]["shard_status"],
                           marked=REPORT_MARKED.get((pack, sid), ""), load=load,
                           arm_thr=" ".join("%.1f" % x for x in a), ref_thr=" ".join("%.1f" % x for x in b),
                           thr_ratio=r6(thr), tpot_ratio=r6(ratio(statistics.mean(at), statistics.mean(bt))),
                           method="mean(arm launches)/mean(ref launches), before.0, same nodes"))
write_csv("paired.csv", paired)

# ------------------------------------------------------------------ (e) STRESS
stress = []
for c in cases:
    if c["type"] == "S" and c["arm"] == "fton":
        r = dict(pack=c["pack"], shard=c["shard"], case=c["case"], status=c["status"], removal=c["removal"])
        r.update({k: c["d"].get(k, "") for k in (
            "victims", "transactions", "detect_s", "commit_tx_s", "detect2_s", "commit2_tx_s", "max_itl1_s",
            "max_itl2_s", "max_itl_s", "failed_requests", "ref_row", "deg1_active_gpus", "deg1_s", "deg1_thr_ratio",
            "deg1_tpot_ratio", "deg_active_gpus", "deg_s", "deg_thr_ratio", "deg_tpot_ratio", "rest_active_gpus",
            "rest_s", "rest_thr_ratio", "rest_tpot_ratio", "post_pre_thr", "rejoin_after_release_s")})
        stress.append(r)
write_csv("stress.csv", stress)

# ------------------------------------------------------------------ (f) GSM8K from the GSM_POOL lines of GSM_MD
gsm, scope = [], None
with open(GSM_MD) as f:
    for n, line in enumerate(f, 1):
        line = line.strip()
        m = re.match(r"## (.+)$", line)
        if m:
            scope = m.group(1)
            continue
        src = "%s:%d" % (os.path.basename(GSM_MD), n)
        m = re.match(r"GSM_POOL PHASE (\S+): accuracy (\S+)$", line)
        if m:
            gsm.append(dict(scope=scope, item="%s accuracy" % m.group(1), value=m.group(2), source=src))
        m = re.match(r"GSM_POOL JUDGED (.+?): mean (\S+) pp, lower bound (\S+) pp vs (\S+) pp: (.+)$", line)
        if m:
            gsm.append(dict(scope=scope, item=m.group(1), mean_pp=m.group(2), lower_bound_pp=m.group(3),
                            margin_pp=m.group(4), value=m.group(5), source=src))
        m = re.match(r"GSM_POOL BAD answers: (.+)$", line)
        if m:
            gsm.append(dict(scope=scope, item="BAD answers", value=m.group(1), source=src))
        m = re.match(r"GSM_POOL_VERDICT (.+)$", line)
        if m:
            gsm.append(dict(scope=scope, item="GSM_POOL_VERDICT", value=m.group(1), source=src))
if not any(r["item"] == "GSM_POOL_VERDICT" for r in gsm):
    warn("%s: no GSM_POOL_VERDICT line" % GSM_MD)
write_csv("gsm.csv", gsm, ["scope", "item", "mean_pp", "lower_bound_pp", "margin_pp", "value", "source"])

# ------------------------------------------------------------------ (g) excluded + diagnostic
excluded = [dict(pack=s["pack"], shard=s["shard"], slot=s["slot"], status=s["status"], verdict_src=s["verdict_src"],
                 marked=s["marked"], verdict=s["verdict"][:300]) for s in shards if s["status"] != "VALID"]
for c in cases:
    if c["status"] == "FAIL" and c["shard_status"] == "VALID":
        excluded.append(dict(pack=c["pack"], shard=c["shard"], slot=c["slot"], status="FAIL (case " + c["case"] + ")",
                             verdict_src="removal_check.py", marked="", verdict=c["removal"]))
write_csv("excluded.csv", excluded)
hang = []
for c in cases:
    if c["pack"] in DIAGNOSTIC_PACKS:
        res = c["res"] or {}
        rows = res.get("rows", [])
        hang.append(dict(pack=c["pack"], shard=c["shard"], shard_status=c["shard_status"],
                         verdict=next(s["verdict"] for s in shards if (s["pack"], s["shard"]) == (c["pack"], c["shard"]))[:300],
                         case=c["case"], arm=c["arm"], state=c["state"],
                         error=res.get("error", ""), rows_done=" ".join(r["label"] for r in rows if r.get("rc") == 0),
                         failed_row=" ".join("%s(rc %s, failed %s)" % (r["label"], r.get("rc"), r.get("failed_requests"))
                                             for r in rows if r.get("rc") not in (0, None)),
                         removal=c["removal"], **{k: c["d"].get(k, "") for k in
                                                  ("thr_before.0-l32", "thr_before.1-l32", "thr_before.0-l128")}))
write_csv("hangprobe.csv", hang)

dep32 = []
for (pack, sid), cs in by_shard.items():
    if pack not in DEP32_PACKS:
        continue
    ft, mn = sib(cs[0], "fton"), sib(cs[0], "main")
    if len(ft) != 1 or len(mn) != 1:
        warn("%s %s: expected one FT and one main case" % (pack, sid))
        continue
    f, m_ = ft[0]["d"], mn[0]["d"]
    order = "".join("F" if c["arm"] == "fton" else "M" for c in sorted(cs, key=lambda c: c["order"]))
    for load in ("l32", "l128"):
        lab = "before.0-" + load
        r = dict(pack=pack, shard=sid, slot=cs[0]["slot"], order=order, shard_status=cs[0]["shard_status"],
                 removal=ft[0]["removal"], load=load, world=ft[0]["res"].get("world"), victims=f.get("victims", ""),
                 main_before_thr=m_.get("thr_" + lab), ft_before_thr=f.get("thr_" + lab),
                 ft_main_thr=r6(ratio(f.get("thr_" + lab), m_.get("thr_" + lab))),
                 ft_main_tpot=r6(ratio(f.get("tpot_" + lab), m_.get("tpot_" + lab))),
                 ft_after_before_thr=r6(ratio(f.get("thr_after.0-" + load), f.get("thr_" + lab))),
                 method="one launch per arm; failover fields as failover.csv (loss-load at l32)")
        r.update({k: f.get(k, "") for k in ("failed_requests", "max_itl_s", "detect_s", "commit_tx_s", "ref_row",
                                            "deg_active_gpus", "deg_thr_ratio", "deg_tpot_ratio", "rest_thr_ratio",
                                            "rest_tpot_ratio", "rejoin_after_release_s")})
        dep32.append(r)
write_csv("dep32.csv", dep32)


def case_model(cdir):
    """R1 or DS from the case's meta.json model path (a restart shard runs both models)."""
    name = os.path.basename(jload(cdir + "/meta.json")["model"].rstrip("/"))
    if name.startswith("DeepSeek-R1"):
        return "R1"
    if name.startswith("MiniMax-M3.1"):
        return "DS"
    warn("%s: unknown model %s" % (cdir, name))
    return name


# ------------------------------------------------------------------ (h) main warm restart
rcases = [c for c in cases if c["arm"] == "main-restart" and c["status"] == "VALID"]
restart, rsha = [], {}
if rcases:
    # the definition below is the same in every restart pack only if the packs' readouts are the same files
    rsha = {}
    for pack in sorted({c["pack"] for c in rcases}):
        rsha[pack] = tuple(hashlib.sha256(open("%s/%s/harness/final/%s" % (LOGS, pack, s), "rb").read()).hexdigest()
                           for s in ("readout_restart.py", "readout_restart_loss.py"))
    rdiff = {p: ("; readouts differ from %s's (readout_restart.py %s, readout_restart_loss.py %s)" % (
        sorted(rsha)[0], *("same" if a == b else "DIFFERENT" for a, b in zip(rsha[p], rsha[sorted(rsha)[0]]))))
        if rsha[p] != rsha[sorted(rsha)[0]] else "" for p in rsha}
    log("restart readouts identical across packs:", len(set(rsha.values())) == 1)
    rdout = {}
    for pack in sorted({c["pack"] for c in rcases}):
        hdir = "%s/%s/harness/final" % (LOGS, pack)
        paths = [c["path"] for c in rcases if c["pack"] == pack]
        tag = pack.replace("pack-", "")
        for script, flags, name in (("readout_restart.py", ["-B"], "restart"),
                                    ("readout_restart_loss.py", ["-I", "-B"], "restart_loss")):
            jpath = "%s/%s-%s.json" % (OUT, name, tag)
            rc = subprocess.run(["/usr/bin/python3"] + flags + [hdir + "/" + script] + paths + ["--json", jpath],
                                capture_output=True, text=True)
            log(rc.stdout.strip())
            if rc.returncode:
                warn("%s %s: rc %d %s" % (pack, script, rc.returncode, rc.stderr.strip()[-300:]))
            for r in jload(jpath):
                rdout[(name, os.path.basename(r["case"].rstrip("/")), pack)] = r
    for c in rcases:
        cname, res = c["case"], c["res"]
        rr, rl = rdout.get(("restart", cname, c["pack"])), rdout.get(("restart_loss", cname, c["pack"]))
        if rr is None or rl is None:
            warn("%s: no restart readout" % c["path"])
            continue
        relaunch = jload(os.path.dirname(c["path"]) + "/" + jload(c["path"] + "/meta.json")["relaunch"] + "/result.json")
        kill = res["kills"][0]["kill_wall_s"]
        if abs(rr["t0"] - kill) > 1e-3 or abs(rl["kill_wall_s"] - kill) > 1e-3:
            warn("%s: kill stamps differ (result.json %s, readout_restart t0 %s, readout_restart_loss %s)" % (
                c["path"], kill, rr["t0"], rl["kill_wall_s"]))
        k2fa = relaunch["first_token_wall_s"] - kill
        if rr["problems"]:
            warn("%s: readout_restart problems %s" % (c["path"], rr["problems"]))
        restart.append(dict(
            model=case_model(c["path"]), mode=c["mode"], pack=c["pack"], shard=c["shard"], case=cname,
            kill_to_first_answer_minus_client_stop_s=r6(k2fa - rl["client_stop_s"]), kill_to_first_answer_s=r6(k2fa),
            client_stop_s=rl["client_stop_s"], down_s=r6(rr["down_s"]), first_token_s=r6(rr["first_token_s"]),
            exit_s=r6(rr["exit_s"]), harness_gap_s_excluded=r6(rr["harness_gap_s"]),
            failed_requests=rl["failed_requests"], in_flight_at_kill=rl["in_flight_at_kill"],
            **{"phase_" + k.split("/")[-1] + "_s": v for k, v in rr["phases"].items()},
            definition="kill -> first answer minus client stop: relaunch result.json first_token_wall_s - "
                       "kills[0].kill_wall_s - readout_restart_loss.py client_stop_s" + rdiff[c["pack"]],
            source="%s/result.json; restart-%s.json; restart_loss-%s.json" % (
                c["path"].replace(W + "/", ""), c["pack"].replace("pack-", ""), c["pack"].replace("pack-", ""))))
restart.sort(key=lambda r: (r["model"], ("none", "offline", "online").index(r["mode"])))
write_csv("restart.csv", restart)

# ------------------------------------------------------------------ (i) open-loop timeline
TL_RULE1 = {"harness": True, "client": True}
tcases = [c for c in cases if c["arm"] == "timeline" and c["status"] == "VALID"]
tl_kills, tl_bins, tl_kinds, tl_runs = [], [], [], []
valid_bins = {}  # (model, kind) -> [window bins]
for c in tcases:
    jp = c["path"] + "/open_loop_timeline.json"
    if not os.path.exists(jp):
        warn("%s: no open_loop_timeline.json" % c["path"])
        continue
    t = jload(jp)
    model = case_model(c["path"])
    if t.get("rule1") != TL_RULE1:
        warn("%s: readout rule1 %s, expected %s" % (jp, t.get("rule1"), TL_RULE1))
    cl = t.get("client") or {}
    tl_runs.append(dict(model=model, pack=c["pack"], shard=c["shard"], case=c["case"], job_valid=t["job_valid"],
                        job_why="; ".join(t["job_why"]), rate_target=t["rate"], rate_factor=t["rate_factor"],
                        achieved_rate=r6(t["achieved_rate"]), sent=t["sent"],
                        rerun_same_seeds=t["rerun_same_seeds"], client_lag_p99_s=cl.get("lag_p99_s"),
                        client_lag_max_s=cl.get("lag_max_s"), late_sends=cl.get("late_sends"),
                        arrivals=cl.get("arrival_draws"), source=jp.replace(W + "/", "")))
    for w in t["windows"]:
        tl_kills.append(dict(model=model, pack=c["pack"], cycle=w["cycle"], kind=w["kind"],
                             victim=";".join(map(str, w["victim"])) if isinstance(w.get("victim"), list) else w.get("victim"),
                             baseline_tok_s=r6(w.get("B")), min_bin_pct=r6(w.get("min_pct")),
                             mean_post_pct=r6(w.get("mean_pct")), proportional_pct=w.get("proportional_pct"),
                             deficit_tokens=r6(w.get("deficit_tokens")), rejoin_s=r6(w.get("rejoin_s")),
                             valid=w["valid"], why="; ".join(w["why"]), source=jp.replace(W + "/", "")))
        if t["job_valid"] and w["valid"]:
            valid_bins.setdefault((model, w["kind"]), []).append(w["bins"])
    # the readout's own per-kind curves are the per-bin mean over this run's valid windows
    for kind, per in t["kinds"].items():
        mine = [w["bins"] for w in t["windows"] if w["kind"] == kind and w["valid"]]
        if any(abs(statistics.fmean(b[i]["pct"] for b in mine) - per["mean"][i]) > 1e-6 for i in range(len(per["mean"]))):
            warn("%s: per-kind %s mean does not match its windows" % (jp, kind))
POST0 = 12  # readout PRE_BINS: bins 0..11 are before the kill
for model in ("R1", "DS"):
    runs = [r for r in tl_runs if r["model"] == model]
    if not runs:
        continue
    for kind in ("crash", "hang", "node"):
        ws = valid_bins.get((model, kind), [])
        why = sorted({k["why"] for k in tl_kills if k["model"] == model and k["kind"] == kind and not k["valid"]})
        row = dict(model=model, kind=kind, n_valid=len(ws),
                   n_invalid=sum(1 for k in tl_kills if k["model"] == model and k["kind"] == kind and not k["valid"]),
                   runs=len(runs), packs=" ".join(sorted({r["pack"] for r in runs})), invalid_reason="; ".join(why),
                   method="per-bin mean (median) of pct over the valid windows of every run")
        if ws:
            mean = [statistics.fmean(b[i]["pct"] for b in ws) for i in range(len(ws[0]))]
            med = [statistics.median(b[i]["pct"] for b in ws) for i in range(len(ws[0]))]
            row.update(mean_post_min_pct=r6(min(mean[POST0:])), mean_post_mean_pct=r6(statistics.fmean(mean[POST0:])),
                       median_post_min_pct=r6(min(med[POST0:])),
                       median_post_mean_pct=r6(statistics.fmean(med[POST0:])))
            for i, b in enumerate(ws[0]):
                tl_bins.append(dict(model=model, kind=kind, bin_start_s=b["t_rel_s"], bin_end_s=b["t_rel_s"] + 10.0,
                                    served_tok_s_pct_of_pre_kill_mean=r6(mean[i]),
                                    served_tok_s_pct_of_pre_kill_median=r6(med[i]), n_kills=len(ws)))
        tl_kinds.append(row)
write_csv("timeline_runs.csv", tl_runs)
write_csv("timeline_kills.csv", tl_kills)
write_csv("timeline_kinds.csv", tl_kinds)
write_csv("timeline.csv", tl_bins)

# ------------------------------------------------------------------ all cases
allrows = []
for c in cases:
    r = dict(pack=c["pack"], model=c["model"], shard=c["shard"], slot=c["slot"], type=c["type"], kind=c["kind"],
             shard_status=c["shard_status"], status=c["status"], removal=c["removal"], mode=c["mode"], arm=c["arm"],
             launch=c["launch"], case=c["case"], state=c["state"])
    r.update(c["d"])
    r["path"] = c["path"].replace(W + "/", "")
    allrows.append(r)
write_csv("all_cases.csv", allrows)
write_csv("shards.csv", shards)

# ------------------------------------------------------------------ markdown
md = []
P = md.append


def table(header, rows):
    P("| " + " | ".join(header) + " |")
    P("|" + "|".join("---" for _ in header) + "|")
    for r in rows:
        P("| " + " | ".join(str(x) for x in r) + " |")
    P("")


nvalid = {}
for s in shards:
    nvalid.setdefault(s["pack"], [0, 0])
    nvalid[s["pack"]][0 if s["status"] == "VALID" else 1] += 1
P("# WideEP FT final benchmark numbers (final2)")
P("")
P("Generated by `aggregate_final.py` (stdlib only). FT %s vs main %s. Every number below is a row of the CSV named "
  "in its section. Only VALID shards count; a case whose `removal_check.py` reports a rank removed beyond the "
  "victims is FAIL. Cells read `n median [min..max]`." % (FT_SHA, MAIN_SHA))
P("")
P("Packs (VALID / other shards): " + ", ".join("%s %d/%d" % (p, *nvalid.get(p, [0, 0])) for p, m, k in PACKS
                                               if p not in pending) + ".")
P("")
P("Pending (no verdicts.txt yet; every table below is without them): " + (", ".join(pending) or "none") + ".")
P("")
P("## (a) Healthy overhead, arm / reference (`healthy.csv`)")
P("")
P("Paired rows: same `before.k-<load>` label in the arm case and the reference case of the same shard (P shards: "
  "before.0 and before.1 each; F32 shards: before.0). Throughput = `output_throughput`, TPOT = `mean_tpot_ms`. "
  "Source packs: %s. In EPLB none, the FT config is main+staticlb plus the FT flag." % ", ".join(final_packs))
P("")
table(["model", "comparison", "shards", "mode", "load", "throughput ratio", "mean TPOT ratio"],
      [[r["model"], r["comparison"], "%s %s" % (r["shards"], r["source_type"]), r["mode"], r["load"],
        cellr(r, "thr_ratio"), cellr(r, "tpot_ratio")] for r in healthy])
P("### Pareto points, P shards (`pareto.csv`)")
P("")
P("Absolute values per bench row: tok/s/GPU = `output_throughput` / GPUs (16); tok/s/user = bench `user_throughput`; "
  "concurrency = load per GPU x 16.")
P("")
table(["model", "arm", "conc/GPU", "tok/s/GPU", "tok/s/user", "mean TPOT ms"],
      [[r["model"], r["arm"], r["conc_per_gpu"], cellr(r, "tok_s_gpu", 5), cellr(r, "tok_s_user", 4),
        cellr(r, "mean_tpot_ms", 4)] for r in pareto])
P("## (b) Failover, FT-on F32 cases (`failover.csv`)")
P("")
P("One shard per model x kind x mode in the FINAL packs (n=1 per cell; `pooled` rows pool the 3 EPLB modes). Times "
  "after the kill (hang: the stop). detect = `degraded_seen_unix`; commit = the removal transaction's `ended_unix_ms` "
  "(status.jsonl). Max ITL: the largest inter-token latency within one request (gap between consecutive token stamps of the same request; "
  "not the gap between served tokens of all requests), window [kill-5 s, kill+400 s]. Degraded and restored ratios are vs the "
  "reference row `before.0-l32` of the same case (loss-load runs at l32): throughput from loss-load stamps in the "
  "degraded window [commit+10 s, admission began-2 s] / restored window [admission ended+10 s, stop-2 s]; TPOT = mean "
  "per-request (e2el-ttft)/(out-1) over requests inside the window, vs the same over before.0-l32's requests. "
  "post/pre = after.0-l32 / before.0-l32 bench throughput.")
P("")
table(["model", "kind", "mode", "max ITL s", "detect s", "commit s", "failed req", "degraded thr", "degraded TPOT",
       "restored thr", "restored TPOT", "post/pre thr", "rejoin after kill s", "rejoin after release s (node)"],
      [[r["model"], r["kind"], r["mode"]] + [cellr(r, k, 3 if k.endswith("_s") else 4) for k in
                                             ("max_itl_s", "detect_s", "commit_tx_s", "failed_requests", "deg_thr_ratio",
                                              "deg_tpot_ratio", "rest_thr_ratio", "rest_tpot_ratio", "post_pre_thr",
                                              "rejoin_after_kill_s", "rejoin_after_release_s")] for r in failover])
P("### Rejoin pause, per rejoin event (`rejoin.csv`)")
P("")
P("install s = the survivors' full pause for the admission of the lost ranks: `ended_unix_ms - began_unix_ms` of the "
  "COMMITTED admission transaction in status.jsonl (PROPOSE to COMMIT; ready = the joiners' ready report). One row per "
  "VALID FT-on F32 case of the FINAL packs (R1 and DS). Bound: %.1f s (DESIGN.md:583; "
  "`readout_external_join.py:48,151`, `<=`); the FINAL packs' in-job readout only reports the pause. %d of %d rejoins "
  "within the bound." % (REJOIN_PAUSE_BOUND_S, sum(e["within_bound"] for e in rejoin), len(rejoin)))
P("")
table(["model", "kind", "mode", "shard", "admission gen", "added ranks", "install s", "propose->ready ms",
       "ready->installed ms", "within bound"],
      [[e["model"], e["kind"], e["mode"], e["shard"], e["admission_generation"], e["added_ranks"],
        fmt(e["install_s"], 4), e["propose_to_ready_ms"], e["ready_to_installed_ms"],
        "yes" if e["within_bound"] else "NO"] for e in rejoin])
P("## (c) Regimes, per case (`regimes.csv`)")
P("")
P("Block reuse: R1/DS online node loss at l32, FT on, block reuse false vs true on the same victim node and kill "
  "draw. F128: online node loss with the loss-load at l128 (saturated); its ratios are vs `before.0-l128` of the "
  "same FT case.")
P("")
table(["model", "regime", "shard", "pack", "status", "max ITL s", "commit s", "failed", "degraded thr / ref",
       "degraded TPOT / ref", "restored thr / ref", "ref row", "reason"],
      [[r["model"], r["regime"], r["shard"], r["pack"].replace("pack-", ""), r["status"], fmt(r["max_itl_s"], 4),
        fmt(r["commit_tx_s"], 3), fmt(r["failed_requests"]), fmt(r["deg_thr_ratio"]), fmt(r["deg_tpot_ratio"]),
        fmt(r["rest_thr_ratio"]), r["ref_row"], r["reason"][:120]] for r in regimes])
P("")
P("## (d) Same-node paired launches: FT-off vs main (OA) and HEALTHY-TIGHT (HT) (`paired.csv`)")
P("")
P("Ratio = mean(arm launches) / mean(reference launches) on before.0, launches alternating on the same 4 nodes "
  "(ABA or BAB). OA: FT-off / main, online EPLB; HT: FT-on / main+staticlb, EPLB none.")
P("")
table(["shard", "comparison", "order ran", "status", "load", "arm tok/s", "ref tok/s", "thr ratio", "TPOT ratio"],
      [["%s %s" % (r["shard"], r["slot"]), r["comparison"], r["order"][:r["launches_ran"]] if r["marked"] else r["order"],
        r["shard_status"] + (" (" + r["marked"] + ")" if r["marked"] else ""), r["load"], r["arm_thr"], r["ref_thr"],
        fmt(r["thr_ratio"]), fmt(r["tpot_ratio"])] for r in paired])
P("## (e) STRESS cascade 16 -> 15 -> 14 -> 16 (`stress.csv`)")
P("")
for r in stress:
    P("- %s %s (%s): victims %s; transactions %s; removals %s." % (r["shard"], r["case"], r["status"], r["victims"],
                                                                    r["transactions"], r["removal"]))
    P("- First crash: detect %s s, commit %s s, max ITL %s s. Second crash: detect %s s, commit %s s, max ITL %s s. "
      "Failed requests %s." % (fmt(r["detect_s"], 3), fmt(r["commit_tx_s"], 3), fmt(r["max_itl1_s"], 4),
                               fmt(r["detect2_s"], 3), fmt(r["commit2_tx_s"], 3), fmt(r["max_itl2_s"], 4),
                               fmt(r["failed_requests"])))
    P("- vs %s: 15 GPUs (%s s) thr %s, TPOT %s; 14 GPUs (%s s) thr %s, TPOT %s; restored 16 (%s s) thr %s, TPOT %s; "
      "post/pre %s; rejoin %s s after release." % (
          r["ref_row"], fmt(r["deg1_s"], 4), fmt(r["deg1_thr_ratio"]), fmt(r["deg1_tpot_ratio"]), fmt(r["deg_s"], 4),
          fmt(r["deg_thr_ratio"]), fmt(r["deg_tpot_ratio"]), fmt(r["rest_s"], 4), fmt(r["rest_thr_ratio"]),
          fmt(r["rest_tpot_ratio"]), fmt(r["post_pre_thr"]), fmt(r["rejoin_after_release_s"], 4)))
P("")
P("## (f) GSM8K accuracy (`gsm.csv`, the GSM_POOL lines of %s, not recomputed)" % os.path.basename(GSM_MD))
P("")
P("In-job verdicts of the GSM8K shards are FAIL by the harness rejoin-key bug (see the md); re-judged with the fixed "
  "key in `verdicts-rejudged.txt` (pack-GSM-S-9403606, pack-W3-R1.G.0-9407015). MiniMax-M3.1-Flash uses chat "
  "prompts; DeepSeek-R1 plain prompts. Judged rows: mean difference and its lower bound vs the non-inferiority "
  "margin. The GSM8K FT cases run no fixed-load loss-load row, so they are in `all_cases.csv` only.")
P("")
table(["scope", "item", "mean pp", "lower bound pp", "margin pp", "value", "source"],
      [[r["scope"], r["item"], r.get("mean_pp", ""), r.get("lower_bound_pp", ""), r.get("margin_pp", ""), r["value"],
        r["source"]] for r in gsm])
P("## (g) Excluded: INVALID / FAIL shards and FAIL cases (`excluded.csv`)")
P("")
table(["pack", "shard", "status", "verdict source", "note", "verdict"],
      [[r["pack"], r["shard"], r["status"], r["verdict_src"], r["marked"], r["verdict"][:220].replace("|", "/")]
       for r in excluded])
P("## (h) Main warm restart, FT off (`restart.csv`)")
P("")
P("n = 1 per model and EPLB mode. Pre-registered metric: kill -> first answer minus the client stop "
  "(`first_token_wall_s` of the relaunch's result.json - the restart case's `kills[0].kill_wall_s` - "
  "`client_stop_s` of readout_restart_loss.py, the harness time between the client's SIGTERM and its exit). Beside "
  "it, readout_restart.py's down_s = exit_s (kill -> GPUs free) + first_token_s (relaunch -> first answer), which "
  "excludes the harness gap between the two; requests failed at the kill from readout_restart_loss.py. Every row is "
  "a rank crash (one self-killed rank, scenario crash) of main %s; R1 offline and online come from the crash shards of "
  "pack-RR-9353988, the other four rows from pack-RESTART-TIMELINE-9404835. Readouts identical across the two "
  "packs: %s." % (MAIN_SHA, "yes (same sha256 of readout_restart.py and readout_restart_loss.py)"
                  if len(set(rsha.values())) == 1 else "NO, see each row's definition"))
P("")
table(["model", "mode", "pack", "shard", "case", "kill -> first answer - client stop s", "kill -> first answer s",
       "client stop s", "down s", "exit s", "first token s", "harness gap s", "failed requests"],
      [[r["model"], r["mode"], r["pack"].replace("pack-", ""), r["shard"], r["case"],
        fmt(r["kill_to_first_answer_minus_client_stop_s"], 5),
        fmt(r["kill_to_first_answer_s"], 5), fmt(r["client_stop_s"], 4), fmt(r["down_s"], 5), fmt(r["exit_s"], 4),
        fmt(r["first_token_s"], 5), fmt(r["harness_gap_s_excluded"], 4), fmt(r["failed_requests"])] for r in restart])
P("## (i) Open-loop timeline, FT on, EPLB none (`timeline_kinds.csv`, `timeline_kills.csv`, `timeline_runs.csv`)")
P("")
P("readout_open_loop_timeline.py's open_loop_timeline.json per run (job rule 1 given as `harness=ok client=ok`). Per "
  "kind: the per-bin mean (median) of served tok/s as % of the window's pre-kill mean B, over the valid windows of "
  "every run of the model (same-seed re-runs pooled); min and mean over the 30 post-kill bins. A kind with no valid "
  "window is reported with n = 0 and the reason of its invalid windows. Per-bin curves: `timeline.csv`.")
P("")
table(["model", "kind", "valid windows", "invalid windows", "runs", "mean curve: post min %", "post mean %",
       "median curve: post min %", "post mean %", "invalid reason"],
      [[r["model"], r["kind"], r["n_valid"], r["n_invalid"], r["runs"], fmt(r.get("mean_post_min_pct"), 4),
        fmt(r.get("mean_post_mean_pct"), 4), fmt(r.get("median_post_min_pct"), 4), fmt(r.get("median_post_mean_pct"), 4),
        r["invalid_reason"]] for r in tl_kinds])
table(["model", "pack", "job valid", "rate target /s", "achieved /s", "sent", "client lag p99 s", "lag max s",
       "late sends", "re-run due"],
      [[r["model"], r["pack"], r["job_valid"], r["rate_target"], fmt(r["achieved_rate"], 5), r["sent"],
        fmt(r["client_lag_p99_s"], 3), fmt(r["client_lag_max_s"], 4), fmt(r["late_sends"]), r["rerun_same_seeds"]]
       for r in tl_runs])
table(["model", "pack", "cycle", "kind", "victim", "B tok/s", "min %", "mean post %", "proportional %", "valid", "why"],
      [[r["model"], r["pack"].replace("pack-", ""), r["cycle"], r["kind"], r["victim"], fmt(r["baseline_tok_s"], 5),
        fmt(r["min_bin_pct"], 4), fmt(r["mean_post_pct"], 4), fmt(r["proportional_pct"], 4), r["valid"], r["why"]]
       for r in tl_kills])
P("## Diagnostic: HANGPROBE2 and HANGPROBE3 (`hangprobe.csv`; reported, not judged)")
P("")
P("HANGPROBE2 (pack-HANGPROBE2-9403567, 1 shard) and HANGPROBE3 (pack-HANGPROBE3-9404297, 2 shards) are FT-on "
  "kvtight probe runs; every shard verdict is INVALID (result state missing: the HANGPROBE3 probe runs were aborted "
  "after reproducing the hang). Both packs are counted in the shard accounting above and listed in (g); no number of "
  "theirs is pooled.")
P("")
table(["pack", "shard", "shard verdict", "case", "arm", "state", "rows done", "failed row", "removals"],
      [[r["pack"].replace("pack-", ""), r["shard"], r["verdict"].replace("|", "/")[:160], r["case"], r["arm"], r["state"],
        r["rows_done"], r["failed_row"], r["removal"][:160]] for r in hang])
P("## DEP32, R1 online, 2 x 8-node shards, one node loss (`dep32.csv`; world 32, not pooled with DEP16)")
P("")
P("One launch per arm. FT/main and after/before = `output_throughput` of before.0 (main vs FT case) and after.0 / "
  "before.0 of the FT case. Failover fields use the failover-table methods (loss-load at l32; degraded ratios vs "
  "before.0-l32 of the FT case).")
P("")
table(["shard", "status", "order", "victims", "load", "main tok/s", "FT tok/s", "FT/main thr", "FT/main TPOT",
       "FT after/before", "failed", "max ITL s", "commit s", "degraded thr", "degraded TPOT", "restored thr", "removals"],
      [["%s %s" % (r["shard"], r["slot"]), r["shard_status"], r["order"], r["victims"], r["load"],
        fmt(r["main_before_thr"], 6), fmt(r["ft_before_thr"], 6), fmt(r["ft_main_thr"]), fmt(r["ft_main_tpot"]),
        fmt(r["ft_after_before_thr"]), fmt(r["failed_requests"]), fmt(r["max_itl_s"], 4), fmt(r["commit_tx_s"], 3),
        fmt(r["deg_thr_ratio"]), fmt(r["deg_tpot_ratio"]), fmt(r["rest_thr_ratio"]), r["removal"]] for r in dep32])
P("## Parse warnings")
P("")
for w_ in warnings or ["none"]:
    P("- " + w_)
P("")
with open(OUT + "/FINAL_NUMBERS.md", "w") as f:
    f.write("\n".join(md))
log("wrote FINAL_NUMBERS.md; warnings", len(warnings))
