# Bench audit: charts 1-3 on the final build (79dc3673bb), 2026-12-03
Script: `rebuild_final.py` (read-only over logs/). Every `opt2-matrix-<job>.out` line 1 says `commit=79dc3673bb` for the 13 listed jobs, and also for EPLB-none jobs the list omits: 9551779/9551780 (CONC 512), 9554907/9554908/9556161/9556162 (2048). Excluded: 9556811 (empty), 9554909 (f38a8d59ff), 9551776/9553669 (hang only). The final matrix has 2 faults per (model, EPLB, kind, CONC); kinds k1 = rank crash, k4 = node-process loss (all 4 ranks SIGKILLed). Old charts: chart 1 and chart 3 used 4ee3ae448c, chart 2 used 9cb74b9f60 (`opt2-rejoin-9505858.out` line 1, AFTER_SHA). Each chart is single-build internally, but none uses the final build.

## (a) Are the log lines in the final build? Restore line: yes. Rejoin timeline: no.
- Chart 1 comes from `tools/opt2_survivor_phases.py`, which parses `RESTORE_RE` (`tools/opt2_failover_driver.py:40-44`). The line is present: `opt2-matrix-9551777/r1_offline/server.node1.log`: "Rank 6 restored membership generation 1 in 1844 ms. Loaded 86 experts (2292187136 bytes) ... KV cache shrink 297 ms, remap 415 ms, back 647 ms, ... load 318 ms". Each job has 118 such lines.
- Chart 2 (`tools/opt2_rejoin_phases.py:27-31`) needs the "Rank N membership generation G timeline. Wall clock" and "sampled its first step" lines. The final build logs 0 of either, so the critical path and the **Placement plan** segment cannot be rebuilt. Present: the committed admission `TransactionSummary` (began/ended, i.e. the pause) and the rejoin-generation restore lines. The driver's RESTORE_RE misses the rejoin lines because they say "KV cache quota unchanged"; the script relaxes the regex.
- Method check on the old instrumented jobs (`rejoin_method_check_old.csv`): the slowest rank's KV and copy times match the critical-path values (R1 online crash copies 432/404/412 vs 412; M3 offline node KV 160/36 vs 161/37). So KV cache, weight copies and total are reproducible from final logs; the plan time ends up inside coordination.
- Outputs: `failover_phases_final.csv` + `survivor_phases_final.csv` and `rejoin_phases_final.csv` (CONC 512, crash/node, chart columns, job ids; `plan_placement_ms` is left empty); `*_all.csv` hold CONC 2048 and k2/k3.

Chart 1, final build, CONC 512, n=2 per cell. Split = the lower (median) fault's slowest restoring survivor; time in s: total | KV remap / spare-slot backing / weight copies / coordination. The old chart value, as `failover_phases()` computes it, is in brackets.
| cell | crash | node loss |
|---|---|---|
| R1 none | 1.89 (3.34) \| .36/.60/.04/.89 [2.49 \| .67/.87/.05/.90] | 2.99 (3.00) \| .87/.61/.63/.88 [3.25 \| .87/.84/.67/.87] |
| R1 offline | 1.75 (1.90) \| .53/.62/.03/.56 [2.00 \| .37/.90/.14/.60] | 3.01 (3.36) \| .58/.52/.60/1.31 [2.97 \| .83/.74/.67/.73] |
| R1 online | 2.00 (2.43) \| .20/.72/.23/.85 [2.46 \| .37/.96/.23/.92] | 3.06 (4.22) \| .50/.61/1.08/.87 [3.18 \| .65/.91/1.00/.63] |
| M3 none | 1.48 (1.60) \| .24/.59/.11/.54 [2.15 \| .31/1.15/.02/.67] | 1.76 (1.78) \| .26/.60/.33/.57 [2.64 \| .80/.78/.38/.68] |
| M3 offline | 1.54 (1.65) \| .45/.33/.02/.74 [1.72 \| .32/.27/.19/.93] | 2.63 (2.76) \| .70/.53/.32/1.08 [2.16 \| .43/.64/.36/.73] |
| M3 online | 1.15 (1.55) \| .25/.25/.16/.49 [1.41 \| .24/.40/.12/.65] | 2.32 (2.47) \| .25/.71/.66/.70 [2.45 \| .36/.77/.60/.72] |

Chart 2, final build, CONC 512, median of 2 rejoins, in ms: total / KV / copies / coordination (plan included) [old: total / KV / plan / copies].
R1 none crash 371/10/4/357 [334/17/64/3]; node 621/28/5/589 [714/36/176/2]. R1 offline crash 446/11/4/431 [458/17/97/3]; node 629/30/5/595 [670/41/162/3]. R1 online crash 940/12/373/555 [1124/17/234/412]; node 1429/63/404/962 [1418/36/486/401].
M3 none crash 599/10/3/587 [347/17/15/3]; node 697/30/3/664 [737/40/13/3]. M3 offline crash 506/9/3/494 [507/17/37/2]; node 641/28/3/610 [819/99/25/3]. M3 online crash 603/26/209/369 [697/17/33/221]; node 982/32/225/725 [1029/36/161/252].

## (b) Trend sanity
- **R1 crash, EPLB off/offline/online = 2.5/2.0/2.5 s is noise.** Old faults: none 2.22/2.49/2.74, offline 1.99/2.00/2.26, online 2.34/2.46/2.65. The gap comes from KV remap (.67 vs .37) and coordination (.90 vs .60), and neither depends on EPLB. In the final build the KV ordering flips (.36/.53/.20) and the EPLB-off faults spread from 1.89 to 3.34 s. Do not tell an "offline is fastest" story.
- **MiniMax crash, online 1.4 s vs off 2.1 s: mostly old-build outliers.** Old EPLB-off faults were 7.45/1.82/2.15 s and offline 7.49/1.67/1.72 s; the first fault takes 7.4-7.5 s, and node, EPLB off, fault 2 took 8.34 s. In the final build the gap is 0.1-0.3 s (off 1.48/1.60, online 1.15/1.55).
- **Spare-slot backing larger with EPLB off: real for MiniMax only.** M3 back is 1.15/.27/.40 s old and .59/.33/.25 s final. With EPLB, replicas already sit on survivors, so the slowest survivor places fewer new experts (47 vs 26-28 in the old build; 1.5 vs 0.9-1.2 GB final). R1 shows no such effect (.87/.90/.96 old, .60/.62/.72 final).
- **Node-loss weight copies scale with bytes, but not linearly.** R1: 5.7-5.9 GB took 0.64 s, 7.6 GB (online) took 1.39 s. M3: 3.3-3.5 GB took 0.33 s, 4.3 GB took 0.63 s. That is 5-9 GB/s, yet R1 3-rank offline moved 7.7 GB in 0.37 s. Claim scaling qualitatively; quote no bandwidth.
- **Coordination is a remainder, not a constant.** It is 0.6-0.9 s only at 32 req/GPU (final: 0.49-1.31). At CONC 2048 R1 coordination is 1.8-2.5 s, because commit to first token takes about 1.4 s (9551777 k1: commit 2.33 s, first token 3.75 s). At 512 the first token even arrives before the commit (9551781: 1.95 vs 1.75 s).
- **Rejoin: coordination dominates, mostly the survivors' request-gather wait for the joiner** (140-390 ms). Online EPLB adds copies on the joiner (R1 about 380 ms, M3 about 210 ms), reproduced in the final build. But placement plan is non-zero in every mode (old 13-176 ms off/offline). "Online adds the plan" is wrong; "online makes the plan larger" is right (R1 node: 486 vs 162-176 ms). **R1 node online 1.42 s holds** (final 1.39/1.47 s).
- **Rejoin outliers (±300 ms joiner wait), so n=2-3 medians are fragile.** Old: R1 off crash 632 vs 333/334, M3 off crash 576 vs 347/329. Final: M3 none crash 517/681, M3 offline crash 313/698.
- **Artifacts:**
  - 9555541 k1 kill 0: the driver's `kill_to_first_token` is 29.455 s, while `readout-9555541.csv` gives 1.999 s (the first chunk after commit). The final tables use the readout definition, which equals the driver's everywhere else.
  - `opt_v2_failover_phases.csv` kv/back/load columns for R1 off and offline crash come from a non-restoring rank (experts 0, back 0, load 0.92/1.04 s of waiting). The chart recomputes the split (`svg_charts.py:133-146`), so only the CSV is misleading.

## (c) Chart 3 (lifecycle): computable from the final build (`lifecycle_final.csv`)
- Final build, offline EPLB, CONC 512 (9551781/9551782), n=2 per kind, every bar by Little's law (the `opt2_littles_law.py` method):
  - R1: [100, 94.4, 101.0, 85.6, 100.5]
  - MiniMax: [100, 90.2, 100.7, 81.9, 100.9]
  - The whole-period readout gives degraded R1 96.0/86.4 and M3 90.6/81.8.
- **97% > 15/16 because 32 req/GPU is below saturation.** With concurrency fixed, throughput = C x tokens / latency. Survivors absorb 1/15 more requests, and mean latency rises only about 6% (11.2 s to 11.9 s). 15/16 applies at saturation: at CONC 2048, crash gives 89-95% and node gives 74-77% (≈ 12/16 = 75%). `readout_failover.py:59-61` documents the same. The old 97.0 is the mean of faults at 98.4 and 95.8.
- **Above 100% after rejoin is not a backlog drain.** The load is a closed loop: concurrency stays constant and there is no queue. The gain is in TPOT, not TTFT: 9556124 k4 TPOT drops from 22.36 to 20.73 ms (TTFT .70/.68 s); 9551781 k1 from 10.56 to 10.22 ms; M3 none 9.54/9.52 ms. Request starts get less bursty (busiest 10% of seconds: 0.23 to 0.15 of starts), so waves desynchronize. With online EPLB the placement is also re-planned, and R1 online is highest (101-106%).
- **Definition I propose.** One estimator for all bars (Little's law), over requests started in:
  - healthy: [load start + 1 wave, kill - 1 latency)
  - degraded: [commit + 15 s, rejoin - 1 latency)
  - after rejoin: [rejoin + 1 latency, drain - 1 latency)
  - Label the after-rejoin bar "back to healthy (99-103%)", not a gain.
  - Gap: R1 online crash fault 1 and M3 online crash fault 0 have no after-rejoin window, because the load ended too soon after the rejoin.
- **Unexplained anomaly.** CONC 2048, k1 fault 1 (victim rank 8): EPLB offline 87.7% and online 86.2%, both below 15/16, while EPLB off is 93.8%. Restore lines show 0 requests preempted.

## (d) Recommendations
- **Chart 3: rebuild now** from `lifecycle_final.csv`.
- **Chart 1: rebuild now at n=2** (`failover_phases_final.csv` + `survivor_phases_final.csv` drop into `failover_phases()`); a rerun gets n=3.
- **Chart 2: rebuild now without the plan bar.** Drop "Placement plan" (fold it into coordination) and use `rejoin_phases_final.csv` with a 3-part `REJOIN_PHASES`. Bringing the plan back needs the timeline instrumentation on top of 79dc3673bb: a code change and a build, not a rerun.
- **Rerun for n ≥ 3** (one more fault per cell, pooled with the existing 2):
  - Script: `tools/opt2_failover_matrix.sbatch`, QOS short, 4 nodes, `--time=01:45`, 3 jobs, about 65 min each.
  - Env: `AFTER_SHA=79dc3673bb CONC=512 ISL=1024 OSL=1024 KILLS=1 CYCLE_S=600`. The default CYCLE_S of 360 s ends the load before late rejoins (commit to rejoin is up to 440 s).
  - Job A CASES: `r1_none_k1 r1_none_k4 r1_offline_k1 r1_offline_k4`
  - Job B CASES: `r1_online_k1 r1_online_k4 m31_none_k1 m31_none_k4`
  - Job C CASES: `m31_offline_k1 m31_offline_k4 m31_online_k1 m31_online_k4`
  - Timing basis: 4 cycles took 52-60 min per deployment (sacct 9551779, 9560035).
  - Read out with `readout_failover.py` and `rebuild_final.py`, adding the new job ids to FINAL.
