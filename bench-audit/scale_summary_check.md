# opt2-scale 9591514: DEP8/16/32 readout and restore-phase mechanism (read-only check)

Scope: job 9591514 (`opt2-scale`), build 79dc3673bb (`dep*/commit.txt:1`), DeepSeek-R1-0528-FP4-V2, static EPLB
(`num_slots: 256`, `layer_updates_per_iter: 0`, `dep*/configs/r1-none.yaml:31-32`), CUTEDSL MoE, MTP, one rank
SIGKILLed per cycle (crash0..2), closed loop 32 requests per GPU, ISL/OSL 1024/1024 (`opt2-scale-9591514.out:1`).
W = `.wideep-ft-runs/claude`; L = `W/logs/opt2-scale-9591514`. Code paths are at 79dc3673bb. "inferred" marks a claim no log or
line proves. Scratch parse: `restore_lines.txt` (all survivors' restore lines), not the server logs, except where a
server-log line is cited.

## 1. Readout per world size (n = 3 faults each)

Correction, Dec 4 06:17 PT (worker r98, from reviewer 7fbd6bac): this section's kill-to-commit values are the
driver's own `kill_to_commit_s`, which runs 0.2-0.6 s high and comes after its own first token (DEP16 crash0:
commit 2.188 s, first token 2.011 s). `tools/readout_failover.py`, the definition behind every other failover
number, gives kill to commit 2.070 / 2.178 / 2.233 s at DEP8, 1.543 / 1.663 / 1.610 at DEP16 and
1.297 / 1.332 / 1.348 at DEP32, means 2.16 / 1.61 / 1.33 s (`readout-9591514-dep{8,16,32}.csv`; run with
`--logs-root` pointing at opt2-matrix-<name> symlinks to each `dep<w>`). Use these, never the driver's.

Source key: `ss` = `L/scale_summary.json` (JSON path `[world][fault].key`, line numbers in the CSV `source`
column); `out` = `L.out` table rows 8-16. Per-fault rows with every line number: `scale_summary_check.csv`.

### DEP8 (8 GPUs, 2 nodes, victims rank 5, 6, 7)

| fault | kill-to-commit s | degraded % of healthy | commit-to-rejoin s | rejoin pause s | failed / total |
|---|---|---|---|---|---|
| crash0 (rank 5) | 2.789 (`ss` L21) | 86.2 (L56; 21700.9 -> 18705.2 tok/s) | 317.1 (L22) | 0.609 (`rejoin_pause_rows_s` L59 = driver `rejoin_pause_s` L58) | 0 / 11776 (L16) |
| crash1 (rank 6) | 2.456 (L80) | 78.8 (L115; 22000.1 -> 17329.7) | 313.2 (L81) | 1.497 (rows, L118; driver null L117) | 0 / 11776 (L75) |
| crash2 (rank 7) | 2.996 (L139) | 79.3 (L174; 21810.6 -> 17306.2) | 367.1 (L140) | 0.567 (rows, L177; driver null L176) | 0 / 11776 (L134) |
| mean (range) | 2.75 (2.46-3.00) | 81.4 (78.8-86.2) | 332 (313-367) | median 0.61 (0.57-1.50) | 0 |

### DEP16 (16 GPUs, 4 nodes, victims rank 5, 9, 13)

| fault | kill-to-commit s | degraded % of healthy | commit-to-rejoin s | rejoin pause s | failed / total |
|---|---|---|---|---|---|
| crash0 (rank 5) | 2.188 (L200) | 91.0 (L235; 48620.6 -> 44265.4) | 277.1 (L201) | 0.795 (rows, L238; driver null L237) | 0 / 27648 (L195) |
| crash1 (rank 9) | 1.954 (L259) | 92.1 (L294; 48843.8 -> 44973.6) | 310.2 (L260) | 0.656 (rows, L297; driver null L296) | 0 / 27648 (L254) |
| crash2 (rank 13) | 1.958 (L318) | 87.2 (L353; 49113.9 -> 42816.0) | 359.2 (L319) | 0.580 (rows L356 = driver L355) | 0 / 27648 (L313) |
| mean (range) | 2.03 (1.95-2.19) | 90.1 (87.2-92.1) | 316 (277-359) | median 0.66 (0.58-0.80) | 0 |

### DEP32 (32 GPUs, 8 nodes, victims rank 5, 17, 29)

| fault | kill-to-commit s | degraded % of healthy | commit-to-rejoin s | rejoin pause s | failed / total |
|---|---|---|---|---|---|
| crash0 (rank 5) | 1.454 (L379) | **92.1** against its own post-rejoin rate (88356.4 / 95917.7, L413, L418); the reported 98.4 (L414; 89816.4 -> 88356.4) uses a below-steady baseline, see below | 289.2 (L380) | 0.779 (rows L417 = driver L416) | 0 / 47104 (L374) |
| crash1 (rank 17) | 1.796 (L438) | 93.0 (L473; 95991.1 -> 89264.7) | 304.2 (L439) | 0.847 (rows L476 = driver L475) | 0 / 47104 (L433) |
| crash2 (rank 29) | 1.397 (L497) | 91.3 (L532; 98247.8 -> 89651.9) | 266.2 (L498) | 0.799 (rows L535 = driver L534) | 0 / 47104 (L492) |
| mean (range) | 1.55 (1.40-1.80) | 92.1 (91.3-93.0) with crash0 corrected; 94.2 as reported, not valid | 287 (266-304) | median 0.80 (0.78-0.85) | 0 |

DEP32 crash0's 98.4 % is a baseline artifact, not a result: it exceeds 31/32 = 96.9 %, the share of the world that
survives. Its pre-kill rate, 89816.4 tok/s (`ss` L412), is 6.8 % below its own post-rejoin rate at the same full
width, 95917.7 (L418), and below the next cycles' pre-kill rates, 95991.1 (L471) and 98247.8 (L530). DEP8 and DEP16
show no such gap: every cycle's pre-kill and post-rejoin rates agree within 1.4 % (L54-L357). So the first DEP32
cycle measured its baseline before the closed loop reached steady state (the cause, a start-up ramp, is inferred).
Against a steady baseline crash0 kept 92.1 % (its own post-rejoin rate) or 89.9 % (crash2's pre-kill rate). Never
publish the 98.4 %.

Definitions (code, `W/tools/opt2_failover_driver.py`): kill-to-commit = status-poll time of the first generation that
lists the victim as lost minus the SIGKILL time (L421); commit-to-rejoin = first generation that has the victim back
minus the commit time (L422); degraded % = tokens/s in [commit+15 s, end of degraded - 5 s] over tokens/s before the
kill (L243, L258); `failed` = requests without `ok` over the whole crash cycle (L418), and `failed_in_window` (ss, L52 etc.)
is 0 in all nine cycles too. The driver's `rejoin_pause_s` is null in 4 of 9 cycles (the 0.1 s status poll misses the
"recovering" state, `opt2_scale_matrix.sbatch:87-88`), so the table uses `rejoin_pause_rows_s`
(`opt2_scale_matrix.sbatch:115`, rows 87-90: longest gap between any two response chunks in [rejoin-20 s, rejoin+5 s]). Where
both exist they are equal. DEP8 crash1's 1.497 s is an outlier with no cause found in this check (inferred: a gap in the
window that is not the rejoin; not investigated).

Context for the degraded %: the survivors' share of the world is 87.5 % (DEP8), 93.75 % (DEP16), 96.9 % (DEP32).
Observed means 81.4 / 90.1 / 92.1 % (DEP32 with crash0 corrected, above): DEP16 and DEP32 sit 3.7 and 4.8 points
under it, DEP8 crash1 and crash2 sit 8-9 points under it (78.8, 79.3). The arms also differ in configuration: DEP8
ran `free_gpu_memory_fraction` 0.6, DEP16 and DEP32 0.5 (below). n = 3, no repeat, so the spread (DEP8 78.8-86.2) is unexplained. Possible reasons (all inferred,
not tested): the 3 DEP8 loaders hold 32 + 10.7 experts per layer and run the slowest MoE step; each lost 30 % of its KV
cache quota (section 3.4). DEP8 also ran `free_gpu_memory_fraction` 0.6 against 0.5 at DEP16/32
(`W/tools/opt2_scale_lib.sh:44-45`), a configuration difference between the arms.

Kill-to-commit falls with world size (mean 2.75 -> 2.03 -> 1.55 s) because the restore falls (section 2). The residual
`kill_to_commit - restore total` is 0.31-0.97 s at all three sizes (DEP8 0.97/0.36/0.85, DEP16 0.97/0.40/0.44, DEP32
0.32/0.70/0.31 s); inferred to be failure detection plus abort before the restore timer starts, not studied here.
Commit-to-rejoin (266-367 s) does not depend on world size; it is the replacement rank's restart (inferred; not
decomposed in this check).

## 2. Restore phases per survivor (every survivor's restore line, faults crash0..2)

Source: the restore line of each rank, `L/dep{8,16,32}/r1_none/restore_lines.txt`, degraded generations 1, 3, 5.
Lines: DEP8 1-4, 25-27 (gen 1), 9-12, 32-34 (gen 3), 17-20, 39-41 (gen 5); DEP16 and DEP32 the same blocks per node
(DEP16 gen 1: 1-4, 25-27, 48-51, 71-74; DEP32 gen 1: 1-4, 25-27, 48-51, 72-75, 96-99, 119-122, 143-146, 167-170).
Format: `Rank R restored membership generation G in T ms. Loaded N experts (B bytes), KV cache quota A -> C bytes (X bytes
needed, ...). Phases: prepare, request gather, KV cache shrink, remap, back, back op, load, install, rearm`
(emitter: `rank_failure_recovery.py:929-933`; timers at 757, 780, 897, 903, 927; back/back op/load/install at
`eplb_expert_restore.py:944-950`, and the load/install timers after it).

The `scale_summary.json` `phases_degraded` and the lead's numbers are the **median over all survivors**. In every
cycle the survivors split into two groups, and the median picks one of them:

- loaders: survivors that receive lost experts into spare slots (DEP8 3 ranks, DEP16 11, DEP32 27 per fault; "Loaded N
  experts" > 0);
- non-loaders: the 4 survivors that receive nothing ("Loaded 0 experts") in every fault at every size.

Milliseconds, min-max over survivors and the three faults. "median f0/f1/f2" is what `scale_summary.json` reports.

| phase | world | all survivors (n) | median f0/f1/f2 (= `phases_degraded`) | loaders only (n) | non-loaders only (n) |
|---|---|---|---|---|---|
| prepare | DEP8 | 2-3 (21) | 3/3/3 | 2-3 (9) | 3 (12) |
| prepare | DEP16 | 2-17 (45) | 2/16/3 | 2-17 (33) | 2-16 (12) |
| prepare | DEP32 | 2-3 (93) | 3/3/3 | 2-3 (81) | 2-3 (12) |
| request gather | DEP8 | 2-3 | 2/2/2 | 2-3 | 2 |
| request gather | DEP16 | 2-7 | 7/3/2 | 2-7 | 2-7 |
| request gather | DEP32 | 2-4 | 2/3/3 | 2-4 | 2-3 |
| KV cache shrink | DEP8 | 34-432 | 56/165/87 | 187-432 | 34-165 |
| KV cache shrink | DEP16 | 93-526 | 149/212/200 | 93-526 | 99-157 |
| KV cache shrink | DEP32 | 43-583 | 199/253/276 | 43-583 | 171-280 |
| remap | DEP8 | 37-403 | 270/284/384 | 37-261 | 270-403 |
| remap | DEP16 | 100-570 | 238/392/472 | 100-528 | 230-570 |
| remap | DEP32 | 248-790 | 582/556/556 | 248-790 | 552-610 |
| back | DEP8 | 0-760 | 0/0/0 | 573-760 | 0 |
| back | DEP16 | 0-749 | 593/559/562 | 370-749 | 0 |
| back | DEP32 | 0-258 | 132/117/126 | 98-258 | 0 |
| back op | DEP8 / 16 / 32 | 0-759 / 0-749 / 0-258 | same as back (within 1 ms) | 573-759 / 370-749 / 98-258 | 0 |
| load | DEP8 | 219-994 | 845/989/993 | 219-353 | 845-994 |
| load | DEP16 | 38-800 | 78/236/121 | 38-409 | 677-800 |
| load | DEP32 | 13-279 | 146/78/46 | 13-172 | 174-279 |
| install | DEP8 / 16 / 32 | 2-6 / 2-5 / 2-5 | 2-5 / 3 / 3-5 | | |
| rearm | DEP8 / 16 / 32 | 1 / 1-2 / 2-3 | 1 / 1 / 2 | | |
| total (restore line) | DEP8 | 1813-2153 | 1824/2097/2150 | 1813-2137 | 1824-2153 |
| total | DEP16 | 1216-1561 | 1218/1553/1517 | 1216-1554 | 1223-1561 |
| total | DEP32 | 1088-1141 | 1139/1094/1091 | 1088-1140 | 1093-1141 |

Per-loader work (restore lines, loaders only): experts loaded (summed over layers) and device bytes backed.

| world | loaders | experts loaded per loader | GB backed per loader | all loaders per fault | "needed" KV shrink per loader |
|---|---|---|---|---|---|
| DEP8 | 3 | 606-641 | 15.8-16.7 | 1888 | 17.6-18.6 GB |
| DEP16 | 11 | 78-95 | 2.11-2.56 | 944 | 5.9-6.3 GB (3.77 workspace + experts; from the "needed" field) |
| DEP32 | 27 | 13-24 | 0.33-0.64 | 472 | 7.5-8.2 GB (7.54 workspace + experts) |

Sums: 1888 = 32 x 59, 944 = 16 x 59, 472 = 8 x 59 (lost experts of the victim's rank x 59 MoE layers: 58 + MTP, the 59 is
inferred from the arithmetic).

Observed coupling (restore lines): within one fault, the loaders' `back + load` is the same on every loader (DEP8
834-835, 977, 979 ms; DEP16 671-673, 792-795, 683-685; DEP32 277-278, 192-196, 169-173) and equals the non-loaders'
`load` (DEP8 845, 990, 993; DEP16 678, 800, 690; DEP32 279, 197, 174). `KV cache shrink + remap` is the same on every
survivor (DEP8 325-326, 436-449, 471; DEP16 386-387, 603-604, 672-673; DEP32 780-782, 808-810, 831-833). Each of the two
phase pairs ends at a collective, so a rank that is done early shows the wait as the later phase.

Not in any named phase (worker check, Dec 4 05:07): the restore total minus the sum of the named phases (`back op`
counted inside `back`) is about 645 ms at DEP8, 145 ms at DEP16 and 70 ms at DEP32. Generation 1 lines: DEP8 rank 0
1824 vs 1178 ms and loader rank 7 1813 vs 1169 ms (`dep8/r1_none/restore_lines.txt:1, 25`), DEP16 rank 2 1223 vs
1078 ms (`dep16/...:1`), DEP32 rank 2 1139 vs 1069 ms (`dep32/...:1`). Rank 0 and rank 7 leave the same gap, which
fits `back op` being nested in `back`. The gap falls with world size like the loaders' `back + load`, so section 3.6's
account of the falling total leaves this part out. Code at 79dc3673bb (`rank_failure_recovery.py`): the total starts
at 871 and the first phase timer at 888. In between, untimed, run `wait_for_release()` (874), the expert-restore plan
`_plan_expert_restore` (877, 935-956: CPU only, no collective, the same full plan on every rank), the rank-health
marks (878), the active group (879), the fresh-rows query (880) and the fit check (885). `prepare` and `request
gather` are timed before 871, so they are not part of the total. Inferred, not measured: the plan is the gap. It is
the same work on every rank, which fits the equal gap on loaders and non-loaders. Its size, lost experts per layer
times candidate spare slots (32 x 7 x 32, 16 x 15 x 6, 8 x 31 x 2, ratio 14 : 3 : 1), fitted linearly to the DEP16
and DEP32 gaps predicts about 600 ms at DEP8 against 645 observed. A `plan` phase timer around 874-877 would settle it.

## 3. Mechanism

### 3.1 Why only a subset of survivors loads, and why the median hides it

1. The setup is static EPLB, so each node keeps host (/dev/shm) weights for the **next node's** experts, not its own
   (module docstring `eplb_expert_restore.py:16-18`; `DeploymentHostWeights` 433-456; `next_node_ranks` 635-639 returns
   the next node's ranks when `layer_updates_per_iter == 0`; `_host_weight_ranks` 641-654). A node has 4 GPUs
   (`opt2_scale_matrix.sbatch:8`, `--gpus-per-node=4`), so the lost rank's experts have a host copy only on the **previous
   node** (DEP8 victim rank 5, node 1: node 0).
2. `plan_layer_placement` puts a lost expert into a spare slot of the rank whose node has **no** host copy of it first
   (`has_host_weights[rank, expert_id]` is the first sort key, 137-148, so a later node loss still leaves a copy), then
   the fewest filled spare slots, then a layer-rotated rank order. With every active slot full (`single_replica`, 115;
   256 slots = 256 experts), the lost experts can only go to spare slots.
3. Consequence, verified in the restore lines: the 4 non-loaders are exactly the previous node's ranks. DEP8: ranks 0-3
   in all three faults (restore_lines.txt:1-4, 9-12, 17-20). DEP16: ranks 0-3 (victim 5), 4-7 (victim 9, node 2), 8-11
   (victim 13, node 3). DEP32: 0-3 (victim 5), 12-15 (victim 17, node 4 -> node 3), 24-27 (victim 29, node 7 -> node 6).
   Loaders = world - 1 - 4 = 3 / 11 / 27, lost experts per layer = 256 / world = 32 / 16 / 8, so per loader 32/3 = 10.7,
   16/11 = 1.45, 8/27 = 0.30 experts per layer (matches 641 / 59 = 10.9, 86 / 59, 17.5 / 59).
4. The non-loaders are the copy sources. The server log shows it: DEP8 `server.node0.log:17727-17730` "Rank 0..3 staged
   472 experts out and 0 in (12199136896 bytes) in 18 workspace chunks in 689-718 ms"; the loaders on node 1 stage "0 out
   and 606/641/641 in ... in 218-256 ms" (`server.node1.log:5086-5088`). Sources copy host weights into the loaders'
   all-to-all workspace rows, targets copy out of them (`_stage_slots`, `eplb_expert_restore.py:1027-1086`), with an
   `allgather` barrier per chunk (1069).

The median over survivors therefore reports the non-loaders' view at DEP8 (4 of 7 survivors) and the loaders' view at
DEP16 (11 of 15) and DEP32 (27 of 31). The three DEP8 phases the lead cites are artifacts of this:

### 3.2 back = 0.0 ms at DEP8: not "spare slots already backed"

- Spare slots are **unbacked at every world size**: log `adds up to 32 / 6 / 2 unbacked spare slots per rank`
  (`dep8 server.node0.log:3261`, `dep16 ...:3219`, `dep32 ...:3247`), and the code sizes them as
  `ceil(min(largest_failure x slots_per_rank, experts) / (ep_size - largest_failure))` with `largest_failure = 4` (node
  1's four ranks) (`eplb_expert_restore.py:625-629`, `599-600`, `656-665`): min(4 x 32, 256) = 128
  lost experts over 4 active ranks = 32 at DEP8; ceil(64/12) = 6 at DEP16; ceil(32/28) = 2 at DEP32. They are sized for a whole-node loss; this test
  kills one rank.
- A restore maps device memory for each spare slot that the plan fills before loading into it
  (`restore_lost_experts` 944, `_set_backed` 854-868). A rank that fills no slot has nothing to map and prints
  `back 0`. The 4 non-loaders do exactly that at all sizes (back = 0 on all 12 non-loader lines).
- The three DEP8 loaders do back: **573-613 / 624-700 / 715-760 ms** per fault (restore_lines.txt:25-27, 32-34, 39-41),
  mapping 15.8-16.7 GB each. So the DEP8 median 0.0 is the median of 4 zeros and 3 real values (7 survivors), not a sign
  of free backing.

### 3.3 load = 845-993 ms at DEP8 is a barrier wait; the real load is 219-353 ms

- Non-loaders' `load` = their time in `_stage_slots` + final sync = waiting at the per-chunk `allgather` for the loaders
  (DEP8 18 chunks, 689-845 ms in the server-log "staged" lines) while the loaders are still backing. Loaders' own `back
  + load` equals it within 10 ms (section 2 coupling): 835 ms = 580 back + 255 load.
- The loaders' own load phase is 222-261 / 277-353 / 219-264 ms for 16-17 GB (staged in 218-256 ms: ~70 GB/s).
- Corrected DEP8 `load` for the lead: 845/989/993 (median over survivors, non-loaders) and **219-353 for the loaders**;
  the lead's "989" is the second fault, the third is 993.

### 3.4 Why back, load and KV shrink move with world size

- Experts per loader fall steeply with world size (641 -> 78-95 -> 13-24; section 2), so loaders' staging time falls
  (load 219-353 -> 38-409 -> 13-172 ms), and so does the KV shrink needed for experts (16.7 GB -> 2.1-2.6 -> 0.3-0.6 GB).
- DEP8's KV shrink for experts is the reason for its KV-cache loss: loaders go 59.86 GB -> 41.3-42.2 GB quota (-30 %),
  e.g. `restore_lines.txt:25-26` (`59861106688 -> 42211475456`, `-> 41271951360`), against the 4 non-loaders' -1.9 GB
  (`-> 57948504064`, lines 1-4). DEP16/32 shrink every survivor by the workspace and a little for experts (needed 3.77 /
  7.54 GB base).
- Back time is **not** proportional to bytes: DEP8 loaders map 16 GB in ~580-760 ms (~29 GB/s), DEP16 loaders map 2.2 GB in
  ~590 ms and DEP32 loaders 0.5 GB in ~125 ms (~4 GB/s both). Pooled over the 123 loader lines the correlation of
  `back op` with expert count and with bytes is 0.61; within DEP16 and DEP32 together it is 0.91 with expert count.
  Code facts: `moe_unbacked_slots_set_backed` does one `cudaDeviceSynchronize` per call
  (`cpp/.../unbackedSlotMemory.cpp:662`, the op comment `moeUnbackedSlotOp.cpp:64`) and a `cuMemCreate` + `cuMemMap` +
  `cuMemSetAccess` per run of chunks (`unbackedSlotMemory.cpp:118-150, 192`). Inferred (not measured): the cost per backing
  call scales with the number of runs, one per (layer, weight tensor) with a filled slot, not with bytes. That fits
  DEP8 and DEP16 both touching all 59 layers (about 10 ms per touched layer, similar back time) and DEP32 loaders
  filling only 13-24 slot-layers (about 6-8 ms per slot-layer, one third of the time). DEP8's 10-11 filled slots
  per layer are contiguous in one run per tensor, so its bytes are cheap per run. Back also grows across the DEP8 faults
  (median 580 -> 632 -> 718; no cause found; inferred: allocator or fabric-memory state after earlier cycles).

### 3.5 Why remap grows with world size

- Remap is the all-to-all workspace remap, `self._moe.remap_workspaces(group, fresh_rows)`
  (`rank_failure_recovery.py:900-903`). After a failure `rows_needing_fresh_pages` returns **every row** (all or nothing;
  a survivor maps the failed rank's row, `membership_mnnvl_memory.py:113-137`). `remap` then synchronizes the device,
  unmaps and releases every row, creates and maps a fresh own row, exchanges handles with all active ranks and imports
  the other rows (`membership_mnnvl_memory.py:139-250`; `imported = active - kept - own`, 243): 7 / 15 / 31 imports at
  DEP8 / 16 / 32.
- The per-rank row itself grows with world size: the restore line's "needed" bytes for a non-loader (workspace only) are
  1,885,339,648 / 3,768,582,144 / 7,535,067,136 bytes at DEP8 / 16 / 32 (ratio 1 : 2 : 4), the same value in every
  fault (the all-to-all workspace layout is a function of `ep_size`, `nvlink_one_sided.py:375-390, 570`; the ratio is
  from the logs, the formula's dependence on `ep_size` is inferred from them).
- The median remap mixes two things: the collective wait for the slowest `KV cache shrink` and the remap work. The
  work shows in the survivors that arrive last (loaders at DEP8/16, `KV cache shrink + remap` equal everywhere): minimum
  remap 37-39 (DEP8), 100-146 (DEP16), 248-501 ms (DEP32). The 270/284/384 ms DEP8 median is non-loaders waiting for
  loaders' KV shrink (loaders' max KV shrink 288 / 397 / 432 ms; non-loaders' `KV shrink + remap` = loaders' to within 1 ms).
  At DEP32 almost no wait is left (loaders and non-loaders both 552-610 median), so the median (556-582 ms) is
  mostly remap work.
- Corrected remap ranges for the lead: medians **DEP8 270/284/384**, **DEP16 238/392/472**, DEP32 582/556/556. The work
  alone (minimum over survivors) is 37-39 -> 100-146 -> 248-501 ms.

### 3.6 Why the total restore falls with world size

`total` (restore line): DEP8 1813-2153, DEP16 1216-1561, DEP32 1088-1141 ms. The loaders' `back + load` (the critical
path after KV shrink and remap) falls 834-979 -> 671-795 -> 169-278 ms, while `KV shrink + remap` rises 326-471 -> 386-673
-> 780-833 ms. The first term falls faster, so the sum falls. Inferred: the sum would turn up again at a larger world
(the remap work grows with the rows to import while the per-loader load is already near its floor at DEP32), and a
whole-node failure, which the spare slots are sized for, would load far more per rank; neither was measured here.

## 4. Lead numbers: confirmed or corrected

| lead claim | verdict | evidence |
|---|---|---|
| DEP8 back = 0.0 ms | numbers confirmed (median 0/0/0), **interpretation corrected**: not pre-backed spare slots; 4 of 7 survivors fill no slot, the 3 loaders back 573-760 ms | restore_lines.txt:1-4 vs 25-27; section 3.2 |
| DEP8 load = 845-989 ms | **corrected**: 845/989/993 (third fault 993); these are the non-loaders' barrier wait; loaders' real load is 219-353 ms | section 3.3 |
| DEP16 back = 559-593 ms | confirmed (593/559/562 medians; loaders 370-749) | `ss` `phases_degraded.back` of the DEP16 faults (blocks at L202, L261, L320); restore lines |
| DEP32 back = 117-132 ms | confirmed (132/117/126; loaders 98-258) | same |
| DEP16/DEP32 load = 78-236 ms | **corrected**: DEP16 78/236/121, DEP32 146/78/46, so 46-236 overall; the non-loaders wait 677-800 (DEP16) and 174-279 (DEP32) | section 2 table |
| remap 270-284 (DEP8) | **corrected**: 270/284/**384** | `ss` `phases_degraded.remap` L32, L91, L150 |
| remap 238-392 (DEP16) | **corrected**: 238/392/**472** | `ss` L211, L270, L329 |
| remap 556-582 (DEP32) | confirmed | same |
| back/remap/load change "per-survivor restore phases with world size" | **qualified**: the medians mix two survivor groups (loaders and the 4 non-loaders); per-survivor values differ 10x inside one fault | section 2 |

## 5. What remains inferred or open

- The back-time model (cost per run, not per byte) and the growth of DEP8 back across faults: not measured. A decisive
  probe would be a per-layer timer inside `set_spare_slots_backed` or the C++ `setBacked` (not available at 79dc3673bb).
- Why DEP8 crash1 and crash2 degrade to 79 % (below 87.5 %), and the 1.497 s DEP8 crash1 rejoin pause: untested; n = 3.
- Kill-to-commit's 0.3-1.0 s residual before the restore timer, and the 266-367 s commit-to-rejoin, are not decomposed.
- The DEP8 configuration differs from DEP16/32 in `free_gpu_memory_fraction` (0.6 vs 0.5), so the arms are not identical.
- Every claim above comes from one job (9591514), one build, victims off rank 0's node, one rank per fault. Spare slots are
  sized for a node loss and were never exercised at that size here (a node loss would make every survivor on the lost
  node's neighbours load far more at DEP8: the code comment in `opt2_scale_lib.sh:41-43` states 47.2 GiB per survivor).
