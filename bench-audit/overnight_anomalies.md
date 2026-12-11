# Overnight anomalies (Dec 4 03:10 PT, worker r91; read-only)

Extraction: `tools/restart_cache_phases.py` wrote `restart_9588650_{restart,replacement}.csv` (R1) and
`restart_9588651_{restart,replacement}.csv` (MiniMax-M3.1) here. Paths below are under `logs/` unless they start with `tools/`.

## 1. Step 1 of the local restarts is slow on both models: FlashInfer rebuilds its JIT modules after the workspace moves

Kill to first answer = Relaunch + Load weights + Size KV cache and capture graphs, s (the script's printout):

| job | step 1 | step 2 | step 3 (median) |
|---|---|---|---|
| 9588650 R1 | 280.6 = 43.8 + 63.6 + 173.2 | 218.2 = 47.5 + 58.8 + 111.8 | 237.0 = 48.2 + 76.8 + 112.0 |
| 9588651 M3.1 | 397.0 = 45.3 + 49.2 + 302.4 | 223.9 = 48.6 + 37.1 + 138.1 | 236.4 = 47.9 + 47.8 + 140.7 |

- Where: all of the excess is `executor_creation/profiling_executor_creation` (R1 123.9 s vs 63.3/63.5 s; M3.1 235.3 s vs
  70.3/74.0 s), the memory-profiling warm-up.
  - R1: `sampling_module_prewarm` takes 58-61 s on all 16 ranks in `00_first` and `01_local`, 0.0 s on all ranks in
    `02_local` and `03_local`.
  - M3.1, rank 0 warm-up summary: `sampling_module_prewarm` 62.0 s and `attention_jit` 106.1 s in `01_local`, against
    0.2 s and 3.7/4.1 s in steps 2 and 3. The attention time is one silent 100 s gap after "DFlash: allocated ctx
    buffers" (`opt2-restart-cache-9588651/m31/01_local/server.rank0.log:510-511`). At the same point the cold warm-up
    `00_first` logs "flashinfer.jit: Building JIT module rope", then "page".
- Cause: the warm-up launch `00_first` runs the nfs arm. That arm keeps FlashInfer's JIT tree under
  `FLASHINFER_WORKSPACE_BASE=$RUN/flashinfer/rank-N` on Lustre. The local arm copies that tree to
  `/tmp/c/flashinfer/rank-N` (`tools/opt2_restart_cache.sbatch:120`) and points FlashInfer there
  (`opt2_restart_cache_rank.sh:19-21`). FlashInfer builds with ninja. The copied `build.ninja` and `.ninja_log` name
  only the Lustre paths (`flashinfer/rank-0/.cache/flashinfer/0.7.3/100a/cached_ops/*/.ninja_log`), so the first
  launch at the new path rebuilds every module it uses, and steps 2 and 3 reuse that build.
- Evidence: the rebuild times match the warm-up's build records. The sampling module's slowest object took 60.2 s
  (R1) and 59.7 s (M3.1), against step-1 prewarms of 60.7 s and 62.0 s. For M3.1, rope 33.3 + page 13.9 + fmha_gen
  51.6 = 98.8 s, against the 100 s gap. This is inferred: `/tmp/c` went with the job, so step 1's own ninja log is
  not available.
- The missing FMHA line: in step 1 FlashInfer logs no "Building JIT module" line. There are 0 such lines in
  M3.1's `01_local` to `03_local`, and 4 in its `00_first` (sampling, rope, page, fmha_gen). So the absent FMHA line is
  fmha_gen's build line. MiniMax's own `fmha_sm100` lines are the same 6 in all four launches.
- Effect: the published medians are the step-3 runs (237.0 s and 236.4 s), unaffected. Step 1 is not a warm local
  restart: label it so, or keep n=2 clean local restarts per model.
- Fix for a rerun (lead-owned `tools/`): warm the local arm in place (one unmeasured local launch after the copy),
  or keep the FlashInfer workspace path the same in both arms.

## 2. `rejoin_pause_s` is null in 2 of 3 crashes in both jobs, so each `med_rejoin_pause_s` is n=1

- The `CYCLE` lines of `opt2-restart-cache-<job>.out`:
  - 9588651: null for crash 0 and crash 1, 0.888 s for crash 2.
  - 9588650: null for crash 0 and crash 2, 0.657 s for crash 1.
  - The SUMMARY medians (0.888 s and 0.657 s) are those single values.
- Cause: `opt2_failover_driver.py:246` starts the pause window at `admission_start()` (`:302-305`). That is the last
  "recovering" membership state the about-1 s status poller saw between commit and rejoin. The admission transaction
  lasts 0.34-0.70 s (`TransactionSummary added_ranks=(R,)` in `ft-crash/server.node0.log`). So the poller sampled
  "recovering" in only one rejoin per job; the null crashes go from degraded straight to healthy in
  `ft-crash/status.jsonl`.
- Recomputed in scratch: the driver's longest-gap rule over the same client chunk times, anchored on the
  transaction's `began_unix_ms`. It reproduces both driver values exactly.

| job | crash 0 | crash 1 | crash 2 | median |
|---|---|---|---|---|
| 9588651 M3.1 | 0.647 | 0.852 | 0.888 | 0.852 s |
| 9588650 R1 | 0.643 | 0.657 | 0.584 | 0.643 s |

- Fix (lead-owned `tools/`): anchor the pause on the transaction's start, which `restart_cache_phases.py` already
  parses. Any rejoin pause published from these jobs should use the n=3 values.

## 3. 9587698 (R1, Online EPLB) at 32 requests per GPU: the -3.54% and +19.9% come from two outlying cases

Source: `opt-3arm-r1-online-g16-9587698/summary_3arm.json` `loads["32"]`, and the `[steady] c512_r0` lines of
`opt-3arm-9587698.out`. Cases run in the order A C C A A C C A, and pairs are (01,02), (03,04), (05,06), (07,08).

| case | output tok/s | median TTFT, ms | median TPOT, ms | p99 TPOT, ms |
|---|---|---|---|---|
| 01_A | 46,909 | 1,641 | 9.13 | 9.51 |
| 02_C | 45,251 | 2,364 | 9.25 | 9.54 |
| 03_C | 45,398 | 2,304 | 9.23 | 9.60 |
| 04_A | 45,533 | 2,070 | 9.14 | 9.53 |
| 05_A | 45,454 | 1,959 | 9.22 | 9.60 |
| 06_C | 45,652 | 1,961 | 9.15 | 9.53 |
| 07_C | 44,584 | 2,509 | 9.52 | 10.11 |
| 08_A | 45,795 | 2,022 | 9.12 | 9.51 |

- Throughput: -3.54% is pair 1's delta (02_C against 01_A). The pair deltas are -3.54, -0.30, +0.44 and -2.64%, with
  mean -1.51% and 95% CI ±3.00% (n=4), so there is no detectable difference.
- TTFT: +19.9% is the mean of the per-pair median-TTFT deltas, which are +44.1, +11.3, +0.1 and +24.1%. On the arm
  medians it is +17.3% (A 1,990.5 ms, C 2,333.9 ms). The median TPOT delta is +1.1%.
- Outliers: 01_A, the job's first case, is the fastest case by throughput and TTFT. 07_C is the slowest by every
  metric, the only case with a median TPOT above 9.25 ms or a p99 TPOT above 9.60 ms.
- Checked, no cause found: 07_C's node logs show nothing unusual in the measurement. The only difference from 06_C is
  33 TCPStore connect retries, which happen at server start. None of our jobs shared rack nvl72051 then (9588645 ran
  on nvl72094, 9591463 on nvl72086). 01_A has no log difference either. The cause is unexplained; node state or a
  co-tenant on the rack can't be shown from these logs.
- Reading: in a 35 s run of 1,024 requests at this load, TTFT is set by the first prefill burst and varies by about
  20% between identical cases. Report the pooled delta with its CI, not one pair. Resolving below ±3% needs more
  pairs or longer runs.

## Also seen (section 4 investigates it)

The fault-tolerant replacement's weight load is 2.5-3.7x a full local restart's, from the `restart_*` CSVs:

| model | replacement weight load | local restart weight load |
|---|---|---|
| R1 | 192-200 s | 59-77 s |
| M3.1 | 121-138 s | 37-49 s |

## 4. The replacement's weight load: two costs, and only part of it is co-location (Dec 4 03:30 PT, worker r93)

The 2.5-3.7x compares unlike starts. The local restarts serve `<model>-main.yaml`: FT off and no load balancer
(`tools/opt2_restart_cache.sbatch:47`, launched at :100 and :143). The `ft-crash` arm serves `<model>-none.yaml`:
`enable_wide_ep_fault_tolerance: true` plus a 256-slot load balancer, which FT raises to 352 slots (:169). Its R1
ranks log "Use 51.10 GB on CUDA for model weights", against 42.58 GB in the local restarts. The fair baseline is
the `ft-crash` arm's own initial start: the same configuration, on the same nodes, minutes before the crashes.

Model load (`executor_creation/model: done in`), rank 5's server logs for the local restarts, the same rank for each
pair of initial start and replacement:

| model | FT-off local restarts | FT initial start (ranks 1, 5, 9, 13) | replacement | replacement / initial start |
|---|---|---|---|---|
| R1 | 62.9, 58.3, 76.2 s | 111.5-111.8 s | 200.1, 192.3, 198.6 s | 1.72-1.79x |
| M3.1 | 48.7, 36.7, 47.3 s | 82.0-82.4 s | 120.9, 138.1, 128.8 s | 1.47-1.68x |

- The configuration costs every FT start +35 to +53 s on R1 and +33 to +45 s on M3.1: the initial start minus the
  local restarts. The replacement inherits this cost; it isn't co-location.
- The replacement's own path adds +81 to +88 s on R1 and +39 to +56 s on M3.1: each replacement minus the same
  rank's initial start.

Where the replacement's extra time goes. The timeline is R1 rank 5, crash 0, from `ft-crash/server.node1.log`.
- The replacement uses native checkpoint I/O by design. `_start_alone` (79dc3673bb
  `tensorrt_llm/_torch/distributed/membership/startup.py:379-412`) sets `checkpoint_io_policy` to NATIVE, because
  "a replacement rank loads its checkpoint alone, and rank-striped read-ahead splits the checkpoint reads among the
  ranks of a node". The log agrees: "Checkpoint I/O policy: requested=native, selected=native". The initial start
  instead logs "Rank-striped checkpoint read-ahead activated: local_rank=1, local_size=4, workers=16,
  assigned_bytes=108993399792, checkpoint_bytes=413328348544".
- Native I/O prefetches only a stride of the files. `prefetch_files` (`weight_loader.py:1259-1328`) takes files
  `[local_mpi_rank::local_mpi_size]`. The replacement still counts four ranks on its node: it prefetches 41 of 163
  files (R1), every fourth file from index 1, and 12 files (M3.1), from 02:01:20 to 02:01:30 (10 s; M3.1 11 s). The
  prefetch finishes before mapping starts, so it doesn't overlap the load (`weight_loader.py:1117-1138`). The other three quarters of the files
  are read when the load first touches them; the code's own comment says so (`weight_loader.py:1279-1282`). The
  log line "Prefetching 384.94GB checkpoint files" names the whole checkpoint, not what this rank reads.
- Mapping takes the same time in both starts: the safetensors files are mapped by 02:01:56 (about 25 s; the local
  restart's "Mapping safetensors weights in parallel" bar also reads 25 s).
- The difference is in the module loading loop, "Loading weights 1367/1367". It takes 2:36, 2:31 and 2:35 for the
  three replacements, 1:07-1:39 on the 16 ranks of the initial start, and 0:35-0:43 in the local restarts. M3.1
  logs no such bar; its corresponding span runs from 02:39:57 to 02:41:12 (75 s).
- Host memory shrank before the replacements, from KV cache manager v2's host-tier sizing lines (rank 5):

  | model | local restart | FT initial start | replacement |
  |---|---|---|---|
  | R1 | 835.19 GiB | 738.57 then 726.34 GiB | 561.78 GiB |
  | M3.1 | 828.24 GiB | 772.97 then 756.20 GiB | 589.92 GiB |

  The survivors keep their host tiers, which were sized for "4 co-located rank(s)", and the replacement sizes its own
  for "1 co-located rank(s)".

The lead's four candidates:
- Lustre versus `/tmp` cache: not a factor for weights. Every arm reads the same Lustre checkpoint; the local arm
  moves only JIT and tactics caches (`opt2_restart_cache_rank.sh:19-21`), which act after model loading.
- Extra work inside `model=`: yes. The serialized partial prefetch adds 10-11 s; the rest is the slower loading loop
  (R1 +52 to +89 s against the initial start's ranks).
- Page-cache state and CPU contention: these logs can't separate them. Under native I/O, three quarters of the files
  are read when first touched. If their pages were evicted (available host memory had dropped by 165-183 GiB since
  the initial start), the reads go to
  Lustre with no read-ahead. If the pages were still resident, the loop is slower for another reason, and contention
  with the three serving ranks is the remaining candidate. At the initial start, four ranks ran this loop at once on
  each node and took 67-99 s, so the replacement isn't competing with other loaders. (Inferred; no residency or CPU
  counters were recorded.)

Verdict: two of the three parts are optimization levers, and only the third may be co-location cost.
1. The configuration cost is expected. Readouts should compare the replacement against the FT arm's initial start
   (1.47-1.79x), not against an FT-off restart (2.5-3.7x).
2. The serialized partial prefetch is an optimization lever. A replacement is alone on its node, but it prefetches
   as if three peers will read the rest.
3. The loading-loop gap is also a lever if the cause is reads at first touch: letting a replacement read ahead the
   whole checkpoint, in the background as the initial start does, would overlap those reads with loading. The code
   path may already allow it: with no node communicator, the rank-striped reader runs with `local_size=1`
   (`weight_loader.py:908-909`; untested). If instead the cause is CPU contention with the serving ranks, this part
   is co-location cost.

   One probe decides it (for the lead; not run): a page-cache residency check on the crashed node just before the
   replacement starts (for example `fincore` on the checkpoint files), or one crash with the whole-checkpoint
   read-ahead.

## 5. MiniMax with online EPLB at 32 requests per GPU: why fault tolerance is 1.5% faster (Dec 4, read-only check)

`L` = `logs/opt-3arm-m31-online-g16-9593173/`; 9593175 shows the same slot lines.
**The slot counts.** Both arms are configured with `num_slots: 144` (9 per GPU: 128 experts plus 1 redundant per GPU).
- Source: `tools/bench_opt_steady_3arm.sbatch:64` (`SLOTS_ONLINE=$((128 + WORLD))`) and `:139`, written into both
  `L configs/m31-main-online.yaml:31` and `m31-ft-online.yaml:31`. The two YAMLs differ only by line 4,
  `enable_wide_ep_fault_tolerance: true`. Both set `layer_updates_per_iter: 1`.
- Arm A logs 144 (`L 01_A_default_fence/server.rank0.log:106`). Arm C logs 192 (`L 02_C_ft_fence/server.node0.log:663`),
  because the log prints the total after fault tolerance appends spare slots (`interface.py:629-631`, `:653` at 79dc3673bb).
  Rank 0 says "adds up to 3 unbacked spare slots per rank" (`server.node0.log:2444`). So 192 = 144 active + 48 spare.
- Size: `eplb_expert_restore.py:625-629` (79dc3673bb): the largest recoverable failure is one node, 4 ranks
  (`:600`), so lost = min(4 x 9, 128) = 36 experts over 12 survivors = ceil(36/12) = 3 spares per rank.
- Main has none of this: `git grep -i spare 5a75d47400 -- tensorrt_llm/_torch/moe cpp/tensorrt_llm/runtime/moeLoadBalancer`
  finds only unrelated `decode_spare_sms`.

**What the spare slots mean for routing.** They are not routable.
- `moe_load_balancer.py:447-452`: `active_slot_count_per_rank = total - spare_slot_count`; `spare_slots` are the tail.
- The initial placement in C (`server.node0.log:664`, rank 0, layer 3) has 192 entries: 48 are -1, 128 distinct experts.
  A's has 144 entries, none -1 (`server.rank0.log:107`).
- `moeLoadBalancer.cpp:504-518`: a -1 slot goes into `mUnusableSlots`. `doReplication` and `doPlacement` count only usable
  slots (`:105-112`, `:178-184`), and online updates call them with that mask (`:808-810`). So online EPLB never puts
  an expert in a spare slot. Healthy memory and KV capacity equal FT off (developer guide, "Unbacked spare slots").

**Verdict.**
- (a) Ruled out. C has 144 active slots, the same as A; the extra 48 are empty and out of routing until a failover.
- (b) Not shown, and it points the wrong way. The MoE backend is Cutlass NVFP4 in both arms (`CUTEDSL` is turned down
  for EPLB: A `server.rank0.log:104-105`, C `server.node0.log:611-612`). With spare slots the tuner sees only the
  first 9 weights (`torch_custom_ops.py:310-318`, `cutlass/base.py:255-257`), and the cache-miss lines show
  `[9, 6144, 384]` in both arms (A `:532`, C `node0.log:2664`). The kernels do run over 12 local experts, three of them
  with no rows; if that costs anything it slows C (inferred, not measured).
- (c) Ruled out as a source of difference. One `tactics.json` is copied into the run directory and pinned for all arms
  (`sbatch:165-175`, `:249`); each server loads it ("Loading cache", A `:739`). Keys are the 9-slot layout, so the
  tactic choices are the same.
- (d) Slots, backend, tactics, protocol: ruled out. Every arm sets protocol `fence` (`opt-3arm-9593173.out:14,39,73,107`).
  Not ruled out: the trees differ in more than fault tolerance. Arm A is main plus one load balancer commit; arm C is the FT
  branch, whose diff from main also touches the all-to-all (`nvlink_one_sided.py`, `moeAlltoAllKernels.cu` +505),
  `cuda_graph_runner.py`, `multi_stream_utils.py` and DFlash warmup (`git diff --stat 5a75d47400 79dc3673bb`).
  These are part of the cost being measured, but they could include a speedup.
- Remaining explanation (inferred): no slot effect. All four pairs are positive (+0.57 to +2.31), but offline at 32 is
  -0.85 and online at 128 is -0.42 with the same code, and the 95% interval is only +/-1.14. Treat it as "no measurable
  cost, possibly a small non-slot gain", not as a benefit of fault tolerance. I did not run anything to separate the two.

**Fairness and rerun.** As a healthy-cost measurement it is fair on slots, backend and tactics, so "FT costs nothing here"
holds; to credit or exclude a gain, rerun with arm A on the FT branch tree with the flag off (same code, flag only).

Worker check (Dec 4 05:12): both configs set `num_slots: 144` (`opt-3arm-m31-online-g16-9593173/configs/m31-ft-online.yaml:31`,
`m31-main-online.yaml:31`); arm C's "num_slots = 192" (`02_C_ft_fence/server.node0.log:663`) is those 144 plus 3 empty
spare slots (-1) per rank in its initial assignments (`:664`). The lead's "144 vs 192" premise does not hold.

## 6. Rejoin times depend on which JIT cache slot a replacement gets

Details and every line: `first_replacement_jit.md`. FlashInfer's JIT cache lives in per-process slots
`cache/tensorrt_llm/flashinfer/rank-<slot>`; a process takes the first slot it can lock, from its MPI rank in strides
of its launcher's world size (`tensorrt_llm/llmapi/mpi_session.py:96-112` at 79dc3673bb). A replacement has its own
launcher, so it lands on whatever slot is free, warm or cold for the model:
- bd-A 9588753, R1: offline replacements got their startup slots back and rejoined in 199-210 s; the none replacements
  got other slots and recompiled (final executor creation 161-166 s against 72 s), rejoining in 301-340 s.
- bd-C 9588755, MiniMax offline: the k1 replacement took `rank-52` against `rank-84` to `87` at startup and spent about
  214 s of its 416.3 s rejoin compiling.
So commit-to-rejoin differences between cells in these jobs are confounded by slot luck, plus model-load variance (R1
none k1 loaded weights in 164 s against 113 s offline), and say nothing about EPLB mode or model. Fix (LEAD DECIDE):
a replacement takes the failed rank's slot. Controlled comparisons need that fix or a pre-warmed cache per slot.

## 7. 9591468 (R1, online EPLB): the first default arm stalled at 128 requests per GPU (Dec 4 07:42 PT, worker r100)

Nodes nvl72004-T[14-17], 05:29 to 06:53 (sacct). Rank 0's `[metrics]` lines with at least 100 scheduled requests, in
`opt-3arm-r1-online-g16-9591468/<case>/server.rank0.log` (default) or `server.node0.log` (fault tolerance):

| case | steps | host_step_time > 60 ms | p95 host, ms | prev_device_step_time > 60 ms | p95 device, ms | median device, ms |
|---|---|---|---|---|---|---|
| 01_A default | 1018 | 110 | 139.4 | 103 | 130.1 | 28.3 |
| 02_C to 08_A, each | 1017 to 1019 | 24 to 27 | 30.0 to 31.1 | 25 to 27 | 29.6 to 29.7 | 27.8 to 27.9 |

- Measured: the median step is unchanged, so 01_A is not uniformly slower; about 85 extra steps stall for up to
  500 ms. Split into tenths of the logged steps, 01_A's slow steps run 5, 0, 0, 0, 9, 28, 15, 21, 18, 14 against
  04_A's 6, 0, 0, 0, 8, 12, 0, 0, 0, 0: every arm has a few slow ramp-up steps, and 01_A adds a stall every third
  step or so from the middle of its 128-per-GPU phase to the end. `summary_3arm.json`: output throughput 81,684
  tok/s against 95,083 to 97,756 in the other seven runs at 128 per GPU; at 32 per GPU, which ran first, the same
  arm was the fastest default run (46,442 against 44,353 to 45,753).
- Which rank stalled cannot be read from these logs: only rank 0 writes `[metrics]` lines (`server.rank1.log` has
  none). Inferred: each step's all-to-all waits for every rank, so rank 0's step time is the slowest rank's.
- Done: 9591468 left `FINAL_RUNS` (`design/slides/figs/healthy_cost.py:50`), replaced by 9600747 and 9600748 on
  fresh node sets. Check each rerun's 01_A this way before folding it: `python3 tools/stall_check.py <job log dir>`
  (01_A of 9591468: 135 steps over 1.5 times the median after the first 30, against 19 to 22 in every other case).
- Agent 7e0c6c39 (read-only): the slow steps start near iteration 1448 and persist from 05:45:07 to the end of the
  window; no rank's `server.rank*.log` has a warning, error, Xid, NCCL or timeout line after 05:44:20. Across 16
  three-arm jobs at both loads the first default run deviates from its siblings by -3.3 to +2.9% with no consistent
  sign, except this case's -15.7%, so there is no first-case effect and the reruns need no discarded warm-up case.
