#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""P1S readout (README P1S-1..4 rules): per mode and load, medians over the shards' arms.

Run from W/logs: /usr/bin/python3 -B final4/readout_p1s.py
"strict-valid" uses the shards whose verdicts.txt says VALID; "all" uses every shard (only meaningful under the
warmup amendment, which is the user's decision). Rules: F1/F0 >= 0.98 and TPOT p50 F1/F0 <= 1.02 at l128,
F0/M0 >= 0.98; a mode with < 2 shards is incomplete. ft = F1, ftoff = F0, main = M0.
"""
import glob
import json
import os
import re
import statistics as st

V = {}
for p in glob.glob("pack-P1S-[1-4]-*/verdicts.txt"):
    for line in open(p):
        m = re.match(r"VERDICT shard=(\S+) (\S+)", line)
        if m:
            V[(p.split("/")[0], m.group(1))] = m.group(2).startswith("VALID")
rows = {}
for sj in glob.glob("pack-P1S-[1-4]-*/s*/shard.json"):
    pk, sd = sj.split("/")[0], os.path.dirname(sj)
    sh = json.load(open(sj))
    sid = sh.get("shard") or sh.get("id") or sh.get("name")
    for c in sorted(glob.glob(sd + "/g0/0*")):
        arm = c.rsplit("/", 1)[1].split("-")[-2]
        for load in ("l128", "l4"):
            f = f"{c}/bench/before.0-{load}.json"
            if os.path.exists(f):
                d = json.load(open(f))
                rows.setdefault((sid.rsplit(".", 1)[0], load), []).append(
                    (sid, V.get((pk, sid)), arm, d["output_throughput"], d["p50_tpot_ms"]))
for (mode, load), r in sorted(rows.items()):
    for lab, rr in (("strict-valid", [x for x in r if x[1]]), ("all", r)):
        def g(a, i):
            return [x[i] for x in rr if x[2] == a]
        shards = len({x[0] for x in rr})
        if not (g("ft", 3) and g("ftoff", 3) and g("main", 3)):
            print(mode, load, lab, f"shards={shards} incomplete")
            continue
        f1, f0, m0 = st.median(g("ft", 3)), st.median(g("ftoff", 3)), st.median(g("main", 3))
        t = st.median(g("ft", 4)) / st.median(g("ftoff", 4))
        ok = f1 / f0 >= 0.98 and f0 / m0 >= 0.98 and (load != "l128" or t <= 1.02)
        verdict = "incomplete" if shards < 2 else ("PASS" if ok else "FAIL")
        print(f"{mode} {load} {lab} shards={shards} n(F1,F0,M0)=({len(g('ft', 3))},{len(g('ftoff', 3))},"
              f"{len(g('main', 3))}) F1/F0={f1 / f0:.4f} F0/M0={f0 / m0:.4f} F1/M0={f1 / m0:.4f} "
              f"TPOTp50 F1/F0={t:.4f} spread F0={(max(g('ftoff', 3)) - min(g('ftoff', 3))) / f0 * 100:.2f}% {verdict}")
