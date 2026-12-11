# Failover medians pooled to n=3 per cell, build 79dc3673bb (Dec 4 05:55 PT, read-only)

Per-fault rows: `logs/readout-<job>.csv` (`tools/readout_failover.py`); every fault's value: `bd_pooled_n3.csv`.
All cells: 16 ranks on 4 nodes, CONC=512, ISL=OSL=1024; crash = SIGKILL of one rank (k1), node = SIGKILL of the 4
ranks of one node (k4). Kill to first token = the readout's first chunk after the commit (not the driver's). Rejoin
pause = `rejoin_client_gap_s` (largest chunk gap overlapping the rejoin transaction, -1/+2 s). Median (min-max).

| model | EPLB | kind | n | kill to commit s | kill to first token s | degraded % | commit to rejoin s | rejoin pause s | failed/total |
|---|---|---|---|---|---|---|---|---|---|
| r1 | none | crash | 3 | 1.668 (1.517-2.000) | 2.195 (1.891-3.342) | 91.4 (86.2-95.2) | 288.6 (235.9-339.6) | 0.728 (0.577-0.805) | 0/84,992 |
| r1 | none | node | 3 | 2.532 (2.310-2.614) | 2.987 (2.645-2.997) | 86.4 (83.3-86.7) | 292.2 (201.6-300.5) | 0.837 (0.627-0.974) | 0/84,992 |
| r1 | offline | crash | 3 | 1.530 (1.428-1.730) | 1.901 (1.751-2.333) | 95.5 (90.7-96.4) | 222.1 (198.8-224.4) | 0.760 (0.732-0.772) | 0/81,408 |
| r1 | offline | node | 3 | 2.939 (2.650-3.028) | 3.360 (3.008-3.503) | 86.2 (86.0-86.8) | 206.0 (203.0-209.4) | 0.843 (0.842-0.935) | 0/81,408 |
| r1 | online | crash | 3 | 1.554 (1.335-1.800) | 1.999 (1.888-2.431) | 95.9 (95.6-96.6) | 371.1 (328.3-395.9) | 1.272 (1.225-1.278) | 0/67,584 |
| r1 | online | node | 3 | 3.762 (2.601-3.806) | 4.224 (3.056-4.341) | 85.4 (80.0-85.8) | 250.6 (229.7-321.3) | 1.521 (1.284-1.690) | 0/67,584 |
| m31 | none | crash | 3 | 1.198 (1.080-1.316) | 1.598 (1.483-1.717) | 91.0 (90.9-91.1) | 280.5 (229.4-323.4) | 0.715 (0.560-0.769) | 0/84,480 |
| m31 | none | node | 3 | 1.373 (1.348-1.378) | 1.775 (1.763-1.783) | 79.7 (79.6-81.0) | 211.0 (167.4-271.4) | 0.896 (0.757-1.010) | 0/84,480 |
| m31 | offline | crash | 3 | 1.169 (1.125-1.256) | 1.560 (1.541-1.651) | 91.2 (90.0-91.4) | 363.5 (239.6-416.1) | 0.734 (0.705-0.736) | 0/83,456 |
| m31 | offline | node | 3 | 2.238 (1.316-2.377) | 2.630 (1.694-2.764) | 83.5 (80.0-83.5) | 276.6 (195.8-276.7) | 0.892 (0.771-0.905) | 0/83,456 |
| m31 | online | crash | 3 | 0.802 (0.786-1.039) | 1.152 (1.125-1.551) | 90.6 (88.8-90.8) | 221.7 (214.6-438.9) | 0.900 (0.862-0.938) n=2 | 0/88,064 |
| m31 | online | node | 3 | 2.093 (1.958-2.737) | 2.466 (2.319-3.086) | 81.8 (81.5-81.8) | 337.8 (301.0-339.6) | 1.093 (1.075-1.331) | 0/88,064 |

## Jobs and builds
Every job named here is on 79dc3673bb (`.out` line 1 `commit=` and `commit.txt`), COMPLETED with exit 0; none was
excluded for its build. Per cell, prior job (2 faults per kind) + added job (1 fault per kind): r1 none 9551779 +
bd-A 9588753; r1 offline 9551781 + bd-A; r1 online 9555541 + bd-B 9588754; m31 none 9551780 + bd-B; m31 offline
9551782 + bd-C 9588755; m31 online 9560035 + bd-C (the k2/k3 faults of 9551781/82 are not used). Victims: crash
kills rank 4 then rank 8 in the prior jobs and rank 4 in bd; node kills ranks 12-15 then 4-7 (offline jobs: 4-7
then 8-11) in the prior jobs and 8-11 in bd. Readouts of 9588753-56 were run at 05:42 PT; the six prior CSVs
postdate their job ends and the tool's last edit (Dec 3 00:21), so they were not rerun.
Not pooled:
- rank8-probe 9588756: R1 offline crash at CONC=2048 (rank 8, then rank 4), a different load (healthy 92.4-92.6k
  tok/s against ~46k). Readout: kill to commit 1.540/1.558 s, first token 2.766/3.007 s, degraded 91.1/90.5%,
  commit to rejoin 383.1/261.2 s, rejoin pause 0.768/0.744 s, 0/86,016 failed. STATUS.md's 2.13 s kill to commit
  for it is the median of the driver's 2.594/1.666 s, not the readout's 1.549 s.
- 9556811 (m31 online, CONC=512): Slurm terminated attempt 1 at 03:03 Dec 3; attempt 2 timed out at its first
  kill. No summary.json, 0 transaction lines left, k10 rows overwritten: not readable; 9560035 reran it.
- appendix_rejoin_final.csv's other jobs ran at CONC=2048 (9551777/78, 9554905/06, 9556124, 9556678, 9557542,
  9557846) or k2/k3 only (9556942).

## Cells where n is not 3
Only the m31 online crash rejoin pause (n=2): 9560035 fault 0 began its rejoin 439.9 s after the kill, 8.9 s after
its load's last chunk, so no gap overlaps it. Its degraded window also holds 16.5 s of load drain, so its 88.8%
reads low (the cell median 90.6 is another fault).

## EPLB off: kill to first token against design/data/failover_phases_final.csv
Brackets: the n=3 median minus the csv value.

| cell | n=3 median (min-max) s | faults (readout rows) | first_token_s (lower of n=2) | median_total_s (n=2) |
|---|---|---|---|---|
| r1 crash | 2.195 (1.891-3.342) | 9551779 k1.0 1.891, k1.1 3.342; 9588753 k1.0 2.195 | 1.891 [+0.304] | 2.617 [-0.422] |
| r1 node | 2.987 (2.645-2.997) | 9551779 k4.0 2.997, k4.1 2.987; 9588753 k4.0 2.645 | 2.987 [0.000] | 2.992 [-0.005] |
| m31 crash | 1.598 (1.483-1.717) | 9551780 k1.0 1.598, k1.1 1.483; 9588754 k1.0 1.717 | 1.483 [+0.115] | 1.541 [+0.057] |
| m31 node | 1.775 (1.763-1.783) | 9551780 k4.0 1.783, k4.1 1.763; 9588754 k4.0 1.775 | 1.763 [+0.012] | 1.773 [+0.002] |

The csv's totals_s are exactly these 9551779/80 rows. The lower of n=2 understates crash time to serve by 0.30 s
(R1) and 0.12 s (M3.1); node barely moves. R1's n=2 median was inflated by 9551779's rank-8 fault (first token
1.342 s after its commit, against 0.374 and 0.527 s). Rounded crash/node: R1 2.2/3.0 s, M3.1 1.6/1.8 s, against
the draft chart's 1.9/3.0 and 1.5/1.8 (STATUS.md, Dec 4 04:52 entry).

## Caveats
- Commit to rejoin is confounded by which FlashInfer JIT cache slot a replacement gets (overnight_anomalies.md
  section 6; bd-A R1: none 300.5-339.6 s with recompiles, offline 198.8-209.4 s with slots back) and by
  weight-load variance: do not compare rejoin times across EPLB modes.
- At CONC=512 the survivors are not saturated: degraded % is a latency ratio, not capacity (readout_failover.py:59-61).

## Surprises
- bd-B r1_online calibrated a 17.9 s steady wave (opt2-matrix-9588754.out:19) against 11.5-11.9 s implied by its
  healthy rate (9555541: 11.5 s): its throughput windows use the wrong period and its load ran only 40 waves. Its
  degraded 95.9% and 80.0% (node, the cell min; prior 85.4-85.8) are less exact; timings are unaffected.
- m31 offline node is bimodal: 9588755 committed in 1.316 s (first token 1.694), as fast as EPLB none (1.35-1.38 s),
  against 2.238/2.377 s in 9551782, where the k4 faults came 7th and 8th (after k2/k3, generations 20 and 25),
  detection took 104-115 ms against 13 ms, and fault 0 had 2 chunks before the commit (stale_burst). The median is
  the prior pair's lower value. R1 offline node, same job layout (9551781), does not split (2.650-3.028 s).
- bd-A's R1 faults kept less throughput: crash 86.2% against 91.4-95.2% (none) and 90.7% against 95.5-96.4%
  (offline), node 83.3% against 86.4-86.7% (none); bd-A offline node and every M3.1 bd value sit within 1.3
  points of the prior range. Not explained here.
- rank8-probe: rank 8 first kept 91.1%, rank 4 second 90.5% (CONC=2048): the 87.7% dip in rank8_dip.md followed
  neither the victim rank nor the fault index in this run.
- 0 of 979,968 requests failed across the 36 faults.
