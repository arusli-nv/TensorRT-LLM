# Healthy cost, six cells (Dec 4 03:35 PT, worker r93; read-only)

Fault-tolerant output throughput (arm C, 79dc3673bb) against default TensorRT-LLM (arm A, 5a75d47400) on the same
nodes, per model, EPLB mode and load, from every finished run in `FINAL_RUNS` (`design/slides/figs/healthy_cost.py:49-51`).

Method:
- Source: each run's `summary_3arm.json`, `loads[<load>]["output_throughput"]["C/A"]["pair_deltas_pct"]`.
- Validity: the script's own check (`healthy_cost.py:66-67`): every case present, 0 failed, and every prompt
  completed. All runs used here pass it.
- Pooling: means are over the pooled pair deltas, as `final_deltas()` computes them.
- CI95: t-based over the pair deltas. This is my computation; the script doesn't compute it. Pairs within one job
  share a node set, so the CI understates the variance between node sets.
- Whisker: the min-max line the figure draws (`healthy_cost.py:113-123`), on an axis from -4.0 to +4.0 (`:91`).
  A line past the edge ends in an arrow there, with its mean label left of the line (worker r99, Dec 4 07:08).

| model | EPLB | load per GPU | jobs used (not yet finished) | n | pair deltas, % | mean, % | CI95, % | whisker min to max, % |
|---|---|---|---|---|---|---|---|---|
| R1 | off | 32 | 9587696, 9588347 | 8 | -1.94, -1.37, -0.77, -0.34, -1.74, -3.00, +0.31, -1.22 | -1.26 | ±0.85 | -3.00 to +0.31 |
| R1 | off | 128 | 9587696, 9588347 | 8 | -1.55, -0.09, +0.56, +0.02, -1.68, -0.64, +2.60, -0.04 | -0.10 | ±1.12 | -1.68 to +2.60 |
| R1 | offline | 32 | 9587697, 9591467 | 8 | -1.07, -0.36, -0.86, -1.47, +1.10, -0.00, -1.05, -1.16 | -0.61 | ±0.70 | -1.47 to +1.10 |
| R1 | offline | 128 | 9587697, 9591467 | 8 | -0.48, +0.30, +0.60, -1.42, +0.08, -1.11, -0.63, +1.26 | -0.17 | ±0.75 | -1.42 to +1.26 |
| R1 | online | 32 | 9587698, 9600747, 9600748 | 8 | -3.54, -0.30, +0.44, -2.64, -5.47, +0.46, -4.27, +0.89 | -1.80 | ±2.07 | -5.47 to +0.89 |
| R1 | online | 128 | 9587698, 9600747, 9600748 | 8 | -0.44, -1.48, -1.17, +0.31, -1.34, -0.09, -0.34, -5.83 | -1.30 | ±1.62 | -5.83 to +0.31 |
| M3.1 | off | 32 | 9588645, 9588652, 9597987, 9597988 | 8 | +1.48, -1.25, +1.45, -2.06, +1.27, +0.64, +0.21, -1.77 | -0.00 | ±1.23 | -2.06 to +1.48 |
| M3.1 | off | 128 | 9588645, 9588652, 9597987, 9597988 | 8 | -0.50, +0.21, +1.12, -0.26, -0.02, +0.16, +0.76, +0.49 | +0.25 | ±0.45 | -0.50 to +1.12 |
| M3.1 | offline | 32 | 9593172, 9593174, 9598190 | 6 | -1.56, -1.37, -0.76, +0.29, -2.10, +1.09 | -0.73 | ±1.28 | -2.10 to +1.09 |
| M3.1 | offline | 128 | 9593172, 9593174, 9598190 | 6 | +0.40, +0.87, -1.42, -0.09, +0.64, -1.83 | -0.24 | ±1.19 | -1.83 to +0.87 |

Dec 4 09:01, worker r102: 9600103 is out (lead 08:53, after a brief reinstatement 08:39 to 08:58), so M3.1 offline
stays n=6. With it: -1.19% (±1.36) and -0.27% (±0.87), n=8. Whether it comes back is the user's decision
(`LEAD_NEEDS_USER.txt`, 09:01).

Dec 4 08:17, worker r101: 9600747 and 9600748 joined `FINAL_RUNS` (0 failed, every prompt completed), so every cell
but M3.1 offline has n=8. 9600103 passed the 0-fail check but is out (08:29): one of its runs breaks from its
siblings' step-time profile, the faulty-run rule fixed at 07:45 (`retro.md`) before its data, and no rerun is
allowed (lead 07:54). With it, M3.1 offline would be -1.19% and -0.27% (n=8). `tools/stall_check.py` on each:
- 9600747 and 9600748 (R1 online): after each window's first 30 iterations the two arms' times differ by 0.02 to
  0.21%. The pairs below -4% come from one step of the fault-tolerant run's first prefill burst: 02_C at 32 per
  GPU in both jobs (1,647.5 and 1,640.9 ms against 1,083 to 1,234 ms) and 03_C at 128 in 9600748 (2,106.6 ms
  against 474 to 561 ms).
- 9600103 (M3.1 offline): 03_C at 32 per GPU ran slower over its whole window, 32.14 s against 31.41 to 31.59 s
  after the burst, median step 30.1 against 29.3 to 29.5 ms, 12 steps over 1.5x the median against 6 or 7; that
  gives the -4.31 pair. 02_C's burst had a 1,162.8 ms step. 128 per GPU is clean. Its sibling 9598190 is clean at
  both loads (-0.28% after the burst at 32).
- The axis is now -6.0 to +6.0 with labels every 2% (`healthy_cost.py:91, 104`), so no line ends in an arrow.
| M3.1 | online | 32 | 9593173, 9593175, 9598067, 9599242 | 8 | +1.43, +1.65, +2.31, +0.57, -0.05, -1.01, +1.34, -2.05 | +0.52 | ±1.23 | -2.05 to +2.31 |
| M3.1 | online | 128 | 9593173, 9593175, 9598067, 9599242 | 8 | -0.17, +0.15, -1.02, -0.64, -0.57, -1.75, -1.12, +0.56 | -0.57 | ±0.62 | -1.75 to +0.56 |

Dec 4 07:29, worker r100: 9591468 is out of `FINAL_RUNS`, replaced as a whole job (`USER_VALUES.md:41`, "replace
faulty runs cleanly", and the lead's 07:09 line). Two REPEATS=2 reruns, 9600747 (short) and 9600748 (normal), started
07:27. With 9587698 they give R1 online n=8. Until then R1 online is 9587698's four pairs. The history below is kept
for the record.

Cells outside [-4.0, 4.0] (Dec 4 07:11, worker r99):
- Whisker: only R1 online at 128 per GPU. Its max, +18.30, is pair 1 of 9591468: that job's 01_A at 128 per GPU ran
  81,684 output tok/s against 96,416 to 97,756 in its other three default runs, with p99 TPOT 28.3 ms against about
  20 ms and no server error lines (`L/opt-3arm-9591468.out:22`, `summary_3arm.json` cases). Unexplained. Without that
  pair the cell is -0.89% (n=7). The method fixed before the data keeps it; dropping it is a USER DECIDE item. The
  figure ends the line in an arrow at +4.0. R1 online at 32 per GPU (min -3.54, pair 1 of 9587698, an unusually fast
  01_A, `overnight_anomalies.md` section 3) is now inside the axis.
- CI95, which the figure doesn't draw:
  - R1 online at 32 per GPU: -2.34 to +1.00.
  - R1 online at 128 per GPU: -4.22 to +7.23.
  - M3.1 off at 32 per GPU: -1.24 to +1.23.

Reading:
- Every cell's mean lies between -1.80% and +0.52% (Dec 4 08:29); the notes state 0 to 1.8%.
- One CI excludes zero (updated Dec 4 08:17):
  - R1 off at 32 per GPU: -2.11 to -0.41%, from two node sets (-1.26% ±0.85, n=8), a real cost of about 1.3%.
  - M3.1 online at 32 per GPU no longer does: +0.52% ±1.23 (n=8).
  - R1 offline at 32 per GPU no longer does. With its second node set (9591467) it is -0.61% ±0.70, -1.31 to
    +0.09%, against -1.68 to -0.20% from one node set: the second set's pairs (+1.10, -0.00, -1.05, -1.16) moved it.
  - R1 off at 32 per GPU came from one node set until 9588347 (n=4: -1.10% ±1.11, reaching +0.01%).
- The M3.1 offline and online A arm is main plus 410295fbad, which adds MiniMax-M3 to the load balancer's
  architecture list. Main alone can't serve M3.1 with EPLB (`LEAD_NEEDS_USER.txt:258-263`). The M3.1 off runs use
  plain main.

Supplement: EPLB off at 128 per GPU, pooled with four earlier runs. They use the same builds (MAIN=5a75d47400,
AFTER=79dc3673bb on each job log's first line) and the same pairing on the same nodes, but in the A B C C B A order.
- R1, n=8:
  - Jobs and pairs: 9587696 as above; 9558351 -2.36, -0.60; 9558826 +2.39, -0.97.
  - Result: -0.32% ±1.20, min -2.36, max +2.39.
- M3.1, n=8:
  - Jobs and pairs: 9588645 and 9588652 as above; 9556681 -2.11, -0.36; 9558919 -1.42, -1.76.
  - Result: -0.64% ±0.90, min -2.11, max +1.12.
- Not pooled:
  - 9555657 ran only 4 requests per GPU.
  - None of these runs has a 32-per-GPU load.

Updated 06:20 with 9588347 (COMPLETED 06:16:59, 0:0, 8 cases and 40,960 requests, 0 failed; it passes
`healthy_cost.py:66-67`): R1 off is n=8 at both loads. Still running: 9591468 (R1 online, interactive, since 05:29).

Updated 05:47 with 9591467 (COMPLETED 05:29, 0:0; it passes `healthy_cost.py:66-67`). Still running: 9588347 (R1
off, short, since 05:08) and 9591468 (R1 online, interactive, since 05:29). Submitted for M3.1 n=8, not in
`FINAL_RUNS` until their 01_A passes: 9597987 (none-s3) and 9597988 (none-s4); the other four s3/s4 scripts wait in
`logs/gpu-ready/`. Preview re-rendered 05:46: `logs/paste/draft_healthy_cost.png` (inspected).

Updated 03:39 with 9593173 (completed 03:38:03; 4/4 cases with 5120/5120 and 0 failed). Every M3.1 cell now has
its two jobs. Three runs are unfinished: 9588347, 9591467 and 9591468 (R1). They have been pending on `normal`
since 03:17, with a QOS priority factor of 0 since 03:31 (STATUS.md 03:36). `final_deltas()` picks up each summary
as soon as it exists, so this table and the figure need refreshing once they finish.
