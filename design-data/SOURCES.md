# Chart data sources

All paths are relative to `.wideep-ft-runs/claude`. Two suites feed the charts:
- Final benchmark (FT b286618dd9, main ad2ed4a46f): every file in the first part, built by `build_final.py`.
- Pre-final suite: the files in the second part, which the final benchmark has no equivalent for. Each says so, and
  every chart that draws one labels it.

The files these replace, and the full pre-final record, are in `legacy-suite/` (its `SOURCES.md`).

# Final benchmark

Built by `build_final.py` (stdlib; `/usr/bin/python3 build_final.py`). Shards: the VALID F32 shards
(`status == VALID` in `logs/final-digest/final/shards.csv`) of pack-R1-FINAL-9377774 (DeepSeek-R1) and
pack-DS-FINAL-9377775 (MiniMax-M3.1, written to the `m3_*` names). An F32 shard is one EPLB mode x failure kind (9
per model, n = 1 failure each); it runs a main, an FT-off and an FT-on case on the same nodes, and the FT-on case
has one failure under loss-load at 32 requests per GPU. The P shards (mode none, main+staticlb as a second
reference) are a different design and are not used here; they are in final/healthy.csv and pareto.csv. The `job`
column holds the shard id (e.g. `R1.F32.none.node.4`). Server logs are read only through grep for the lines named
below; `src_*` columns give each value's file:line.

## healthy.csv, m3_healthy.csv (54 rows each = 9 shards x 3 arms x 2 loads)
- Every arm of every F32 shard, runs `before.0-l32` and `before.0-l128` (one measured run each, before any failure).
- output_tok_s_total: `Output token throughput (tok/s)` of `<case>/bench/before.0-l<load>.log`; equals all_cases.csv
  `thr_before.0-l<load>` (checked to 0.01 tok/s). output_tok_s_per_gpu = total / 16 (DEP16).
- tpot_p50_ms: `P50 TPOT (ms)` of the same log. `source` gives both lines.
- arm: main, ft (FT on), ftoff (FT built in, flag off; not drawn). arm_order: the case's position in the shard.
- The healthy chart pairs ft with main per shard: n = 3 shards per mode and load.
- m3_healthy alias_affected = not_assessed: no stream census ran on the final MiniMax-M3.1 packs.

## failover.v2.csv, m3_failover.v2.csv (9 rows each) and r1_failover_table.md, m3_failover_table.md (9 rows each)
- kill_unix_s: `<FT case>/result.json` cycles[0].kill_unix (hang: the stop). Commit: the COMMITTED
  `TransactionSummary` in server.rank0.log whose removed_ranks are the victims; kill_to_commit_s = ended_unix_ms -
  kill, equal to final/failover.csv commit_tx_s (checked to 1 ms).
- kill_to_detected_s = detected_unix_ms - kill; detect_to_propose_ms = began - detected (hang: the 60 s
  confirmation); propose_to_ready_ms = ready - began; ready_to_installed_ms = ended - ready.
- Install phases (restore total, prepare, request gather, KV cache shrink, remap, back, load, install, rearm) as
  min/median/max over every survivor's `Rank N restored membership generation G in ... ms ... Phases: ...` line, from
  the case's server.rank{0,4,8,12}.log (each carries its own node's ranks). A phase a line omits counts 0 ms.
- First steps: rank 0's `[metrics][RANK 0]` lines after the commit line. ResumeState(iteration=N) of the COMMITTED
  MembershipRecord before it; iteration N+1 (in flight at the kill, its line printed after the commit) is skipped
  (`aborted_iteration_metrics_after_commit`). first_step = the next iteration; first_gen_step = the first with
  num_generation_tokens > 0; first_decode_step = the first with no context requests and generation tokens > 0.
  The log second (node 0 wall clock, PST) gives [lo, hi) in ms: lo = max(second, commit) - kill, hi = second + 1 s -
  kill.
- recompute_s (R1): the commit to the first token after the commit of the last surviving in-flight request, from
  `<FT case>/bench/loss-load.stamps.json` (method of logs/m3-nk-analysis.v1/posthoc.py:36-47).
- N-K: nk_tok_s = all_cases.csv deg_thr, the loss-load tokens/s over the degraded window [commit + 10 s, admission
  began - 2 s] (the pre-final suite used [commit + 30 s, rejoin)); healthy_ft_l32_tok_s = ref_thr (the FT case's own
  before.0-l32); nk_pct_of_healthy = 100 x deg / ref; nk_pct_of_proportional = 100 x deg / (ref x active GPUs / 16);
  main_healthy_l32_tok_s = the shard's main before.0-l32.
- Empty: commit_to_first_step_s (the pre-final per-rank step anchor has no final readout); `% T0` = n/a;
  alias_affected = not_assessed.

## rejoin.csv (18 rows = the 9 R1 and 9 DS FT-on F32 cases; `model` column R1 or DS)
- The COMMITTED admission `TransactionSummary` (added_ranks = the victims) in rank 0's log; began/ready/ended raw;
  install_s = (ended - began) / 1000 = the survivors' full rejoin pause (PROPOSE to COMMIT), src_install = its log
  line. join_gap_s and main_longest_gap_same_window_s are empty (no final readout of the gap in the admission
  window). Filter `model == "R1"` for the R1-only figures (design/figures.py:484). Pause bound 3.0 s: DESIGN.md:583,
  tools/final/readout_external_join.py:48,151 (`<=`); the FINAL packs' in-job readout only reports the pause
  (logs/pack-R1-FINAL-9377774/harness/final/readout_external_join.py:72,539). The same values are in
  logs/final-digest/final/rejoin.csv (aggregate_final.py, read from status.jsonl last_transaction).

## r1_join_windows.csv (3 rows = the R1 node shards)
- The `EXTERNAL_JOIN_WINDOW` line (kill->commit, kill->release, release->relaunch, relaunch->first forward,
  relaunch->rejoin commit) and `EXTERNAL_JOIN_REPORT pause max_s` of `<FT case>/external_join_verdict.txt`; pause_s
  equals rejoin.csv install_s.

## r1_join_series.csv (240 rows = 3 node shards x 2 anchors x 40 bins)
- Output tokens/s per 1 s bin from `<FT case>/bench/loss-load.stamps.json` (client stamps; each token stamp weighs
  output_tokens / stamps of its request, as final-digest/final/aggregate_final.py rate()); t_s = bin center, -9.5 to
  +29.5 s. Anchor `failure`: kill_unix. Anchor `ready`: the admission's began stamp, the start of the survivors'
  pause. active_gpus: 16 until kill_to_commit_s, then 12 (failure); 12 until pause_s, then 16 (ready).

## r1_node_restore_memory.csv (12 rows = the survivors of R1.F32.none.node.4, ranks 4-7 lost, generation 2)
- Per rank, from its node's log: the restore line (loaded experts and bytes, KV cache quota before -> after, bytes
  needed, owed workspace, free bytes, requests preempted, KV cache shrink and restore ms), the last `staged ... experts
  out` line before it, and the `returned memory to the KV cache pool after membership generation 3` line (after the
  rejoin). a2a_workspace_logged_bytes: the first `NVLinkOneSided: Allocating workspace with size` line of rank 0's
  log. restore_bytes_minus_loaded_bytes = bytes needed - loaded bytes. All 12 quotas return to their value before the
  loss (kv_quota_after_rejoin_equals_before_loss).

# Pre-final suite (no final equivalent)

- restart.csv, restart_phases.csv: pre-final, DeepSeek-R1 main restart jobs 9253269 / 9253436 / 9253433 (harness
  v19); the final benchmark has no main restart.
- m3_restart.csv, m3_restart_phases.csv: pre-final, MiniMax-M3 (not M3.1, test branch) jobs 9278562 / 9278235 /
  9278241.
- timeline.csv, timeline_kills.csv: pre-final, DeepSeek-R1 open-loop job 9258478; the final benchmark has no open-loop
  run.
- m3_timeline.csv, m3_timeline_kills.csv: pre-final, MiniMax-M3 open-loop job 9283272.
- The "Jobs cited" and "FT healthy GPU memory breakdown" sections at the end are pre-final facts the doc cites.

Their sections from the pre-final record follow unchanged.

## timeline.csv (126 rows = 3 kinds x 42 bins) and timeline_kills.csv (7 rows)

Source: open-loop job 9258478, `logs/timeline-r1-9258478/g0/01-none-timeline/open_loop_timeline.json`. That is the
readout behind `logs/timeline-r1-9258478/open-loop-timeline.txt:1-13`, which is the copy of
`slurm-9258478.out:107-119` (TIMELINE_RESULT at :192).
- Metric: served output tokens per second in each 10 s bin, as % of B. B is the window's mean tok/s over the 2 min
  before the kill (the 12 pre-kill bins; open-loop-timeline.txt:2-8 `B=... tok/s`). The readout uses tok/s, not
  completed req/s, for these % values. Per-bin completed-request % (`completed_pct`) exists in
  `open_loop_timeline_windows.csv` but is not used here.
- bin_start_s / bin_end_s: `windows[*].bins[*].t_rel_s`, 42 bins from -120 to +290 s (the last bin ends at +300 s). The
  bins are the readout's own; no re-binning was done.
- served_tok_s_pct_of_pre_kill_mean / _median: `kinds.<kind>.mean[i]` / `kinds.<kind>.median[i]`. Each is the readout's
  per-bin mean (median) over that kind's valid windows. The minimum of the mean curve matches OLTL_KIND
  `mean_post_min` (open-loop-timeline.txt:9-11: hang 0.0%, crash 34.9%, node 1.4%).
- n_kills: the number of valid windows of that kind (crash 5, hang 1, node 1). It matches OLTL_KIND n_valid
  (open-loop-timeline.txt:9-11).
- timeline_kills.csv: one row per kill from `windows[*]` (cycle, kind, victim, B, min_pct, mean_pct,
  proportional_pct, valid). Same values as OLTL_WINDOW lines open-loop-timeline.txt:2-8.
- Caption facts: rate 41.62 req/s target, 0.8 x FT-off l32, 160,695 sent, client lag max 0.998 s
  (open-loop-timeline.txt:1, :12).

## restart.csv (6 rows)

- main_restart rows: R1_RESTART_RESULT `kill_to_first_answer_minus_client_stop_s`,
  logs/r1-restart-9253269-summary.txt:59 (none), logs/r1-restart-9253436-summary.txt:58 (offline),
  logs/r1-restart-9253433-summary.txt:59 (online). n = 1 per mode. Main relaunches with a warm page cache. The
  "probably not fully warm" note on online 9253433 (logs/c33-perpr-builds.txt:394) was withdrawn at :395: these are
  warm-as-possible restarts, and the online one also copies ~366 GiB of expert weights into /dev/shm. By the same
  page-cache test, offline 9253436 was also partly cold on one node. results/suite-draft.md:124 reports them as is.
- ft_failover rows: median, min and max of failover.csv `kill_to_commit_s` per kind over the 9 cycles (aggregate.txt:670-696).
  The definitions differ: main is kill -> first answer, FT is kill -> commit (serving resumes on commit;
  commit_to_first_step_s and recompute_s in failover.csv give the time after it).

## node window events (open-loop 9258478, cycle 6)

Kill at unix 1795379248.711, which is 12:27:28.7 on the log clock (`open_loop_timeline.json` windows[6].kill_unix). L =
`logs/timeline-r1-9258478/g0/01-none-timeline/`. Offsets are seconds after the kill.
- The dip bins are [+170, +180) at 76.4%, [+180, +190) at 52.2% and [+220, +230) at 13.8% (bin start convention of
  timeline.csv). In the low bins the open-loop queue grows: inflight_end 973 and then 1362 (windows[6].bins).
- Server cause: every surviving rank runs 400-660 ms steps in lockstep. Normal steps here are 18-30 ms for decode and
  about 190 ms for a step with a 1k-token prefill. The slow steps are at 12:30:28-12:30:34 (+179 to +185 s;
  L/server.rank0.log:666474-666821, iters 120803-120819) and at 12:31:07-12:31:24 (+218 to +236 s;
  :671884-673053, iters 121634-121705). Ranks 4 and 8 show the same device step times
  (L/server.rank4.log, L/server.rank8.log, iters 121640-121643).
- They are not the rejoin, not a recompute and not a KV-cache resize. rank 0's log has no membership transaction
  between the node failover (generation 14, committed 12:27:34, :635257) and the admission (generation 15, :708986).
  The only other non-metrics line in 12:29:30-12:32:59 is "The supervisor of node 3 ... connected" at 12:30:24
  (:665915).
- Context: the replacement node was starting at the time.
  - The operator rejoin started its node supervisor at 12:30:17 (+168 s; L/rejoin-node.log:2-4).
  - The replacement ranks started at 12:30:24-25 (:9), created their executors at 12:30:44 and prefetched the
    385 GB checkpoint from 12:30:49.
  - No replacement log line lines up with the start or end of either stall, so the cause is not identified from
    these logs.
  - The survivors' logs show no warning, and /health reports "degraded" with code 200 for the whole window
    (L/health.jsonl:3523-3562).
- Rejoin, for marking on the figure: admission generation 15 began_unix_ms 1795379696064.5, ready 1795379696250.3,
  ended 1795379696725.0 (L/server.rank0.log:708986).
  - Server stamps minus the kill stamp give kill -> admission began 447.4 s and ended 448.0 s, so admission took
    about 0.66 s.
  - The readout's figure-ready values (logs/timeline-r1-9258478/timeline.txt:56-59) are: node release (rejoin start)
    at 1795379369.637 (+120.9 s); kill -> rejoin commit as seen by the client 449.016 s; reintegration pause 0.764 s.
    The readout marks server stamps "NOT usable" for client-time conversion (timeline.txt:1, a converted commit
    0.85 s after the client saw it), so mark the figure with 449.0 s. All of these are outside the [-120, +300] s
    window.
- Missing: the cause of the two stalls. Producing it needs, for example, an nsys or per-kernel trace of a survivor
  in the [+175, +240] s window, or a repeat run that holds the replacement launch back, to test whether the stalls
  follow the replacement's startup.

## restart_phases.csv (42 rows = 3 jobs x 14 segments)

Jobs 9253269 (none), 9253436 (offline), 9253433 (online). The relaunch case is
`logs/r1-restart-<job>/g0/02-<mode>-main-restart-relaunch/` (C below). Each row has its file:line in `source`;
`resolution` says whether the value is a stamp difference, a 1 s log-second difference or a duration the log prints.
- Phase 1, kill -> relaunch:
  - kill_wall_s and gpus_free_wall_s come from the summary's `client:` line (logs/r1-restart-<job>-summary.txt:13).
  - launch_wall_s comes from C/result.json:66.
  - The values match the readout's `RESTART` line (summary:38): kill to gpus free 8.1/9.2/11.7 s, gpus free to
    launch 16.5/18.4/15.3 s.
- Phase 2, process start + model load:
  - launch -> rank 0 process start comes from `WIDEEP_RANK_START ... t=` (C/server.rank0.log:1, a stamp).
  - rank 0 process start -> the `executor_creation/model: done` log second (1 s) includes Python import and MPI init
    (about 23 s in none) as well as the weight load.
  - The logged model duration ("of which", e.g. 51.426 s in none) comes from the `executor_creation: done` breakdown
    line (none :942).
- Phase 3, KV estimation / autotune / warmup + CUDA graph capture: from the model-done second to the
  `executor_creation: done` second (1 s). The "of which" rows sum the logged `done in` durations of both warmup passes
  (memory_profiling and final_executor):
  - attention_jit, general, autotuner, cuda_graph_capture;
  - KV estimation = profiling_kv_cache_allocation + memory_profiling_and_capacity + final_kv_cache_allocation from
    the breakdown line.

  The "of which" rows do not add up to the phase. The rest is the other breakdown items and gaps.
- Phase 3b, executor ready -> HTTP server up: from the `executor_creation: done` second to the first
  `http_server_start: done` second (1 s; none :1209). In this time main starts the attached serving frontends
  ("Launched attached serving frontend", none :950), which import TensorRT-LLM and attach. This segment is not named in
  the midpoint's bar; draw it separately or merge it into phase 4 and say so.
- Phase 4, server ready -> first answer: the HTTP-server-up second to first_token_wall_s (C/result.json:67).
- total: kill_wall_s -> first_token_wall_s, which equals R1_RESTART_RESULT kill_to_first_answer_s (summary:59/58/59;
  340.7 / 354.3 / 493.1 s). It does not subtract the 3-4 s client stop that the suite headline subtracts (337.7 /
  350.3 / 490.1 s). The segments 1 + 2 + 3 + 3b + 4 sum to the total within 0.2 s of rounding.
- Nothing is inferred; every boundary is a stamp or a log line. The 1 s rows can be off by up to 1 s at each boundary.
- Caveat: online's weight load (186.9 s) includes copying the expert weights into host shared memory for online EPLB
  (logs/c33-perpr-builds.txt:393). (The :394 page-cache note was withdrawn at :395.)

## M3 restart and timeline (MiniMax-M3, judged v8)

### m3_timeline.csv (126 rows) and m3_timeline_kills.csv (7 rows)
Same method as timeline.csv:
- Source: logs/timeline-m3-msa-bf16-9283272/g0/01-none-timeline/open_loop_timeline.json (`kinds`, `windows`). This
  is the readout behind /home/arusli/slurm-9283272.out:204-217 (OLTL lines; TIMELINE_RESULT :288).
- The same 42 bins of 10 s from -120 to +290. n_kills: crash 5, hang 1, node 1; all 7 windows are valid.
- The file logs/timeline-m3-msa-bf16-9283272-open-loop.json is the load plan, not the readout.
- Node window caption: results/suite-draft.md:138-141 says the operator rejoin ran ~283 s late (harness watcher
  lapse), so the queue grew at 12/16 capacity.

### m3_restart.csv (6 rows) and m3_restart_phases.csv (42 rows)
Jobs 9278562 / 9278235 / 9278241 (none / offline / online) use the node-local fmha cache. The method is the same as
restart.csv and restart_phases.csv:
- main_restart seconds come from M3_RESTART_RESULT kill_to_first_answer_minus_client_stop_s
  (logs/m3-restart-<job>-summary.txt:61/62/61): 219.22 / 309.88 / 318.86 s, matching results/suite-draft.md:116-118.
- Phases come from logs/m3-restart-<job>/g0/02-<mode>-main-restart-relaunch/{result.json, server.rank0.log} and the
  summary's `client:` line (:13). Each row carries its file:line.
- The segments sum to kill -> first answer (221.2 / 313.9 / 320.9 s, before the client stop is subtracted).
- ft_failover rows: median/min/max of kill->commit over m3_failover_table.md.

## Jobs cited by the blog-shape doc (2026-11-24)
- Real MTP acceptance, R1 no EPLB, n = 3 pairs: 9284484 (logs/r1-unforced-9284484-summary.txt:87, :90); 9269143 is the superseded n = 1 run.
- GSM8K non-inferiority R1 (online EPLB, 3 node losses): 9247238 (logs/r1-correctness-9247238/correctness.txt:27); 13 wrong vs ~9 expected is the post-hoc check in the same readout.
- M3 correctness: 9305273, 9273802. Stream census: 9297416, 9297409, 9293365.
- Harness: the R1 suite mixes harness v18 and v19 (logs/c33-perpr-builds.txt); same method in both.
- Related work: vLLM "Elastic Expert Parallelism in vLLM" (2026-05-14, vllm.ai/blog/2026-05-14-elastic-expert-parallelism); vLLM "Achieving near-zero-downtime scaling in Elastic Expert Parallelism" (2026-10-19); Anyscale "Announcing DP Group Fault Tolerance for vLLM WideEP Deployments with Ray Serve LLM"; vLLM expert-parallel deployment docs (fault tolerance section). Facts taken from search results only, 2026-11-24.
- Healthy extra GPU memory, R1 none, 9249363: KV quota rank 0 main 103.19343 GiB (logs/r1-judged-9249363/g0/01-none-main/server.rank0.log:842) vs FT 103.16999 GiB (02-none-ft/server.rank0.log:4482) = 24.0 MiB; same on every rank (rank 4 :792 / :4369). Scratch = one CU_MEM_ALLOC_GRANULARITY_MINIMUM granule per process (unbackedSlotMemory.cpp:178-185, 226-230 at G); slot-tensor boundary chunks cost 0 for R1 NVFP4 at 16 slots per rank.
- Related work, SGLang (search snippets only, 2026-11-24, to verify by reading): SGLang Elastic EP with Mooncake EP/PG (PR #8961, #10423, #10606, #17374 "back up expert weights in DRAM", #40078 fault-tolerance framework, #33111 scale-down); Mooncake EP adds active_ranks to dispatch/combine; detection timeout-based ~10 s per vLLM RFC #27774; paper "Surviving Partial Rank Failures in Wide Expert-Parallel MoE Inference" (arXiv 2605.10670, EEP): repairs peer set, expert coverage and routing between forward passes, captured kernels survive (table contents, not graph structure), 11 s recovery pause and 8 s reintegration pause for a single rank per a third-party summary (pith.science); LMSYS blog 2026-03-25 eep-partial-failure-tolerance; LMSYS blog 2026-10-21 elastic EP scaling with NIXL.
- R1 online l32 FT stall (healthy-cost figure note): job 9247123, FT launch, iterations 522-680 (first wave, 01:02:12-18 PT 11-22) took 7.37 s on all 16 ranks vs main 4.51 s for the same iterations; FT 127.6 s vs main 124.7 s duration; TPOT p99 12.55 vs 10.04 ms; 1 of 7 FT vs 0 of 7 main launches after page-cache drop; decode-step medians main/FT 16.52/16.49 ms (logs/r1-judged-9247123 summary :43/:45; healthy.csv:26-31). Lead's agent readout 2026-11-24 11:39.
- Under-load GPU memory, healthy window, FT vs main per GPU (gpuapps-*.jsonl nvidia-smi samples every 10 s): 9249363 non-rank-0 GPUs main 163146 vs FT 163488 MiB (01-none-main/gpuapps-nvl72176-T07.jsonl:253; 02-none-ft/...:299); across all 9 R1 judged jobs median +310 to +352 MiB, one GPU per job 100-240 MiB lower (factcheck-delta recompute). Attribution: memory probe 9319280 (pending).

## FT healthy GPU memory breakdown (R1 DEP16, mode none; job 9319280, 2026-11-24)
Probe: logs/part2-jobs/ft-mem-breakdown.sh.v2 (d393b8e6), main e0875638c3 vs FT 4779f0509f, same nodes, two starts, a
.pth hook recording cudaMemGetInfo and torch allocator counters around each FT allocation site on all 16 ranks.
Readout v3 (readout_mem_breakdown.py.v3, b424c2a0; 8bw instrument fix: window end from finished's mtime):
FT_MEM_BREAKDOWN_RESULT VALID (logs/ft-mem-breakdown-9319280/readout-v3.txt). The MEMBD lines of the job log, with
their line numbers in /home/arusli/slurm-9319280.out, are in logs/ft-mem-breakdown-9319280/membd-lines.txt.

| part (per GPU, FT - main) | size | source (slurm-9319280.out line) |
|---|---|---|
| load balancer per-layer state (MoeLoadBalancer.add_layer, 59 calls, outside torch) | +24 MiB | :150 |
| host-exchange MNNVL rows (requested 4194560 B, granule-aligned) | +6 MiB | :153, :157 |
| spare-slot scratch (one granule; granularity 2097152 B from cuMemGetAllocationGranularity) | +2 MiB | :123, :158 |
| backed boundary chunks | 0 | :158 (boundary=0) |
| abort state (1032 B pinned host) and rank mask (32 B device) | ~0 | :156 |
| memory at the KV estimate (used_at_start, calmax_peak) | +30 MiB on all 16 ranks | :125, :137 |
| KV cache budget = 0.8 x (-30 MiB) | -24.0 MiB on all 16 ranks | :140 |
| under load (nvidia-smi, rank process, ready -> finished) | +342 MiB on 15 of 16 GPUs; rank 0's GPU -238 MiB | readout-v3.txt (MEMBD_GPUAPPS_BAND) |

- Expert weights: FT places them in its own cuMem slot memory (create_spare_slot_weights +23270 MiB outside torch, :154;
  active 24398266368 B = planned, :158), so torch-side figures (model bytes, torch peak) are 23.3 GB lower in FT and
  outside-torch figures 23.3 GB higher; this is placement, not extra memory (:126).
- Under load, the +342 MiB splits exactly (readout v4, readout_mem_breakdown.py.v4 5680bc87,
  logs/ft-mem-breakdown-9319280/readout-v4.txt; identical to the byte on all 15 non-rank-0 ranks): expert weights net
  +2 MiB, FT's own non-torch allocations +30 MiB, KV pool -32 MiB, torch allocated +0.2 MiB, torch free cache (reserved
  minus allocated, large pool) +343.8 MiB, unexplained non-torch -2 MiB; torch segments at the peak FT 524 vs main 757.
- The cache part comes from a release and regrowth: after executor creation both arms hold ~6750 MiB free cache; FT's
  RankFailureRecovery.create frees 3448 MiB (check_largest_failure_fits -> StartupMemory.fit_kv_cache -> free_to_keep ->
  torch.cuda.empty_cache(), rank_failure_memory.py:59, 151-170 and rank_failure_recovery.py:295-297 at 4779f0509f), and
  the first two serving steps regrow it by 154 + 3636 MiB (memprobe records 292750.jsonl:827-832), ending 342 MiB above
  main, which keeps its warmup cache. Rank 0's GPU: the cache part is -236.2 MiB.


## Numbers added 2026-12-01 (final pass)

- Ring backup ~92 GiB host RAM per node on DeepSeek-R1 with EPLB off: 26,232,172 B per expert (r1_node_restore_memory.csv
  bytes_per_loaded_expert) x 64 experts per node x 59 MoE layers (236 = 4 x 59 restored per survivor, rows 1-4) = 99 GB = 92 GiB; node RAM 942080 MB = 920 GiB
  (Slurm RealMemory, `sinfo -p batch -o %m`).
- 28% failed requests in Figure 2's default restart: 11,242 / 40,204 (hero_default_restart.json, job 9509779).
- Rejoin plan up to 0.5 s on DeepSeek-R1: rejoin_phases.csv plan_ms max 502.5 (online EPLB, node loss, job 9505858).
- MiniMax-M3.1-Flash one-rank-loss padding (likely, not proven): job 9499907 m31_offline, rank 0 iter log 31.9 -> 34.5
  requests per rank, step 36.5 -> 40.4 ms; CUDA graph batch sizes [... 32, 40, 48 ...] (server.node0.log:389096);
  padding in cuda_graph_runner.py:1258-1266 at 4ee3ae448c.
- Membership sentence (Idea 1): rank_failure_recovery.py _on_record / _install (HostExchange active mask) / _rearm
  (install_mask from ep_group_health) at 4ee3ae448c.
- Rejoin digest and barrier: eplb_expert_restore.py:745-804 (digest), :907-908 (compare with lowest active rank);
  rank_failure_recovery.py:716-723 (INSTALLED only after restore); authority.py:333-342 (mismatch handling).
- Rejoin pause under 1.6 s: max single run 1.577 s (DeepSeek-R1, online EPLB, node loss; rejoin_final.csv / rejoin_phases.csv).
- Replacement startup 3.5 to 6 min: replacement_startup_phases.csv, 208-378 s over 36 runs.

- Spare-slot scratch at most 42 MiB per GPU: `kScratchTileChunks = {16, 4, 1}` granules (unbackedSlotMemory.h:82 at 4ee3ae448c), 2 MiB VMM granule on GB200, one tile per tier cached in the process-wide `UnbackedSlotMemory::getInstance()` (unbackedSlotMemory.cpp:219-228); added by 01c0ff1eab. Measured in job 9519276: +40 MiB bf16 test layer.

## Added Dec 3 01:15 PT (lead; lines checked in the raw logs)
- CUDA graph capture per pass, DeepSeek-R1 4 nodes, main restart in the hero pair (job 9551528): 39.8 s (pass 1,
  purpose=memory_profiling) and 37.5 s (pass 2, final_executor), logs/hero-default-restart-9551528/
  02_measured_restart/server.rank0.log:772, :952. A restart captures twice; a recapture alone is one pass.
- DeepSeek-R1 KV cache quota 53.38 GiB per rank (job 9500879 server.node0.log:4708); max_batch_size=128,
  max_seq_len=2304, so a full batch is 128 x 2,304 = 294,912 tokens (:3417). The token capacity of the quota
  (about 1.5 M) is derived, not logged; cite it as derived.
- Failover readouts on the final build 79dc3673bb: logs/readout-<job>.csv from tools/readout_failover.py (commit =
  the failover transaction's ended_unix_ms; first token = the first chunk after it): hero pair 9551528, hangs
  9553669 (R1) and 9551776 (M3.1), saturation 9551777 (R1) and 9551778 (M3.1), EPLB none at 512 9551779/9551780,
  capacity sweeps 9551781/9551782. Main arm of the hero: logs/hero-default-restart-9551528/measured/restart.json.

## Merged Dec 3 09:42 PT from logs/sources-pending.md (worker entries 02:00-09:21; lead spot-checked the hero
## pair 2 readout rows and failed counts, the graph capture lines, and the R1 KV quota line against the raw files)

### Dec 3 07:43 PT (worker): MiniMax's pause after the resume, final build (slide 25 extra, DESIGN_DOC.proposed.md:188)
- Job 9563183 (cute-stall-probe-k3, 79dc3673bb, MiniMax-M3.1-Flash, EPLB off, 512 in flight, three crashes of ranks
  5, 9 and 13), logs/cute-stall-probe-9563183.out "== failovers": first token 1.905, 1.593 and 1.522 s after each
  kill ("1.5 to 1.9 s"); post-resume stall, the largest inter-chunk gap in [first token, first token + 30 s]
  (readout_failover.py:48), 0.527, 0.475 and 0.575 s ("about half a second"); 0 compiles in each failover window
  ("no kernel compiled"). Rejoins: transaction 0.346, 0.456 and 0.35 s. Same as 9561454's one crash (0.46 s, 0
  compiles).

### Dec 3 05:58 PT (worker): healthy cost of both models; MiniMax online at 512; hero pair 2; planner pair
- Healthy cost, final build, arms A default fence (5a75d47400), B default unset, C FT fence (79dc3673bb), order
  A B C C B A on two node sets per model; the four paired deltas of logs/opt-3arm-<model>-none-g16-<job>/summary.json
  (pair_deltas_pct), mean and range. MiniMax (9556681, 9558919): at 4 req/GPU C/A output throughput -1.33% (-1.62
  to -0.90), B/A +2.55% (+2.28 to +3.12), C/B -3.78% (-3.90 to -3.70), median TPOT C/B +4.11%; at 128 C/A -1.41%
  (-2.11 to -0.36), C/B -1.01% (-1.58 to +0.16). R1 (9558351, 9558826): at 4 C/A -1.55% (-2.18 to -0.92), B/A
  -0.23% (-1.66 to +1.32); at 128 C/A -0.38% (-2.36 to +2.39). 0 failed of 4,288 in each of the 24 cases.
- MiniMax online EPLB at 512 in flight, 9560035 (replaces 9556811), logs/readout-9560035.csv, n=2 each: one rank
  commit 0.92 s, first token 1.35 s, rejoin 0.60 s, 89.7% while degraded; four ranks 2.03 s, 2.39 s, 0.98 s, 81.65%.
- Hero pair 2, 9558544 (logs/hero-pair-9558544-readout.txt, _events.csv): FT 0 of 130,664 failed, 418 in flight at
  the kill; default 9,536 of 40,204 failed (all 425 in flight at the kill; 9,111 of the 9,335 sent before its first
  token), ready 222.8 s and first token 228.2 s after the kill.
- Planner runs, 9558539, exploratory and not a pair (logs/planner-pair-9558539/readout.txt; the closing old arm
  4-a timed out with no fault, so the order old, new, new is confounded): plan failover
  116 ms and 225 ms at one and four ranks with the old planner (one fault each), 26 ms and 59 ms vectorized (two
  each); rejoin plan 170 and 484 ms against 66 and 165 ms.

### Dec 3 04:31 PT (worker): R1 healthy cost pooled; MiniMax online k2/k3; MiniMax claim restated
- R1 healthy cost, paired deltas pooled from logs/opt-3arm-r1-none-g16-9558351/summary.json and
  logs/opt-3arm-r1-none-g16-9558826/summary.json (n = 4 pairs, t = 3.182): C/A output throughput at 4 req/GPU
  -1.55% (95% CI -2.37 to -0.73; deltas -0.92, -1.51, -2.18, -1.59), median TPOT +1.45% +/- 1.25; at 128 req/GPU
  -0.38% +/- 3.18 (deltas -2.36, -0.6, 2.39, -0.97). 0 failed in all 12 cases.
- logs/readout-9557846.csv: M3.1 online at 2048, k2 degraded 89.0%, first token 2.17 s, rejoin txn 0.78 s; k3
  82.95%, 2.45 s, 1.01 s; 0 failed. fig_degraded_final and fig_rejoin_pause_final are complete except 9556811's
  voided lifecycle (not in either chart's 2048 cells).
- talk.py:538 and DESIGN_DOC.proposed.md:179, the MiniMax "7.4 to 8.3 s" restated as two events: streaming
  resumed at about 2 s, then one stall a few steps later, cause not logged; the old driver reported the largest
  gap as kill to first token (WORKER_LOG.md:126-128, rows 3, 4, 5, 12; notes-drafts/results.md:53 for
  the old 7.448 / 8.339 s values in P/logs/opt2-matrix-9488340.out and 9488341.out).

### Dec 3 03:55 PT (worker): DeepSeek-R1 healthy cost on the final build, 9558351 (not yet on a slide)
- logs/opt-3arm-r1-none-g16-9558351/summary.json, same arms and order as 9556681. C/A at 4 req/GPU: output
  throughput -1.21%, median TPOT +1.07% (means of two pairs); at 128 req/GPU: throughput -1.48%, median TPOT
  -0.42%. Each case 0 failed of 4,288. Superseded by the pooled n = 4 entry above (with 9558826).

### Dec 3 03:37 PT (worker): MiniMax healthy cost on the final build, 9556681 (not yet on a slide)
- logs/opt-3arm-m31-none-g16-9556681/summary.json from tools/steady_3arm_summary.py: arms A default fence
  (5a75d47400), B default unset, C FT fence (79dc3673bb), order A B C C B A, same 4 nodes. C/A at 4 req/GPU:
  output throughput -1.51%, median TPOT +1.44% (means of two pairs); at 128 req/GPU: throughput -1.23%, median
  TPOT +0.75%. Each case 0 failed of 4,288. Pooled with 9558919 at n = 4 in the 05:58 entry.

### Dec 3 03:25 PT (worker): 3-crash cascade 9557937 (not yet on a slide)
- logs/readout-9557937.csv: 3 crashes, kill to commit 1.54 s median [1.50-1.81], first token 2.11 s [2.07-2.31],
  rejoin txn 0.32 s, commit to rejoin 289 s [288-293]. logs/opt2-openloop-9557937/openloop.rows.jsonl: 45,792
  rows, all status 200, none with ok false, an exception or errors, none retried.
- logs/readout-9557542.csv adds R1 online k2/k3 at 2048: degraded 89.8 / 81.3%, rejoin txn 1.18 / 1.39 s,
  first token 3.95 / 4.53 s, 0 failed.

### Dec 3 03:21 PT (worker): slide 27, final-build degraded throughput
- data/appendix_degraded_final.csv (svg_charts.appendix_data, build 79dc3673bb, CONC 2048, readouts of jobs
  9551777 9551778 9554905-08 9556124 9556161 9556162 9556678). Medians of two faults per cell. One rank lost:
  R1 89.9 online, 91.4 offline, 94.95 off; M3.1 94.85, 95.05, 95.25. Four ranks: R1 75.25, 76.9, 75.85; M3.1
  76.65, 78.55, 78.6. "90 to 95%" and "75 to 79%"; largest mode gap 5.05 points (R1 k1 off vs online), against
  7.4 points between the two faults of R1 k1 offline (95.1, 87.7) and online (93.6, 86.2).
- 32 per GPU, offline EPLB: logs/readout-9551781.csv R1 k1 95.5/96.4, k4 86.0/86.8 (means 96%, 86%);
  logs/readout-9551782.csv M3.1 k1 91.2/90.0, k4 83.5/80.0 (means 91%, 82%); CONC=512 in each
  logs/opt2-matrix-<job>.out header. No failed request in any appendix row.

### Dec 3 02:00 PT (worker)
- No failed request on the final build: 0 failed in all 59 fault rows with commit 79dc3673bb across
  logs/readout-*.csv (failed_requests column; jobs 9551776-82, 9553669, 9554905-09, hero FT arm 9551528).
  Supports talk.py:716 "none failed in the final failure runs" (the open-loop timeline's notes).
- Cascade, job 9500844, earlier build 4ee3ae448c (logs/opt2-stallprobe-9500844/commit.txt): crashes at
  inject/req.0.done:1 (1796152028.57) and req.1.done:1 (65.5 s later); next fault req.2.done:1 at 708.6 s.
  openloop.rows.jsonl: 22,140 requests started in [crash 1, next fault), all ok with tok == exp; 319 in flight
  at each crash, all ok at full length. All 2,299 not-ok rows started 898 to 1,020 s after crash 1, after the
  hang that ended the run (OVERNIGHT_GPU_RESULTS.md:432-435). Replaces the unsourced "about 23,600".
- Final-build failover readouts (logs/readout-<job>.csv, tools/readout_failover.py, medians of n = 2):
  - 512 in flight, offline EPLB: DeepSeek-R1 9551781 kill to first token 1.83 / 2.60 / 2.90 / 3.18 s for 1-4
    lost ranks, degraded share 96.0 / 94.4 / 88.3 / 86.4%; MiniMax-M3.1-Flash 9551782 1.60 / 1.78 / 2.37 / 2.70 s,
    90.6 / 89.5 / 87.2 / 81.8%. Rejoin transaction 0.45-0.63 s (R1), 0.51-0.66 s (M3.1).
  - 2048 in flight (saturated): R1 offline 9554905 k2 89.5%, k3 79.9%; M3.1 offline 9554906 k2 89.7%, k3 84.2%;
    R1 none 9554907 k1 95.0%, k4 75.9%; M3.1 none 9554908 k1 95.3%, k4 78.6%; planner commit f38a8d59ff 9554909
    R1 offline k1 91.2%, k4 75.4%. GPUs left: 93.8 / 87.5 / 81.3 / 75%.
- Final-build online EPLB rejoin, DeepSeek-R1 (logs/readout-9555541.csv at 512, readout-9556124.csv at 2048;
  medians of n = 2): rejoin transaction 0.94 and 0.90 s for one lost rank, 1.43 and 1.44 s for a lost node, against
  0.45-0.63 s with offline EPLB (readout-9551781.csv). Backs slide 35's "up to 1.4 seconds" on the final build.
- Final-build EPLB-none degraded share at 2048 for 1-4 lost ranks (readout-9554907/9556161 for R1,
  readout-9554908/9556162 for M3.1): R1 95.0 / 86.9 / 79.5 / 75.9%; M3.1 95.3 / 90.3 / 83.8 / 78.6%.
- Hero review (agent bd03be75, logs/hero-review.md): 16 hero numbers confirmed from raw rows, none wrong; the one
  unverifiable item is the default line's imputed tokens for failed streams near the kill.
- CORRECTION to SOURCES.md:79-80 (agent 82c655bf): not all 12 KV cache quotas return after a node-loss restore;
  ranks 2 and 3 end short. On the final build DeepSeek-R1's rank 0 regrows to 56.04 then 55.97 GB against 57.32 GB
  at startup (opt2-matrix-9551781/r1_offline/server.node0.log:4575, :114672, :489206), and 57.65 to 57.58 GB
  against 58.85 GB in 9551779 (r1_none/server.node0.log:4618, :124093, :244880); MiniMax-M3.1 returns to 61.67 GB
  (9551782 m31_offline/server.node0.log:196186, :790176). Talk slide 17 now says "within about 2%".
- SGLang scale-down: PR 33111 (sgl-project/sglang) MERGED 2026-11-27T01:27:12Z (gh pr view, 02:40 PT); talk
  slide 23 and the doc's comparison rows.
- Figure 2 (fig02_hero), job 9551528, both arms on nvl72129-T09 to T12 (logs/hero-paired-9551528.out:3):
  design/data/hero_pair_9551528.csv and _events.csv from tools/hero_pair_readout.py. Default restart: first
  streamed token 229.0 s after the kill (events csv :13); 9,591 of 40,204 failed, 23.9% (measured/part0.json:1):
  the 460 in flight plus 9,131 of the 9,136 sent before the relaunched server came up. Fault tolerant: first token
  3.36 s and 2.60 s after the two crashes (readout-9551528.csv:2-3); 41,795 tok/s on 14 GPUs (csv :29-38); in
  flight 661 against 450 healthy at the same arrivals, so latency x1.47 by Little's law (derived); rejoin gaps
  0.58 and 0.62 s; 0 of 130,664 failed (opt2-openloop-9551528/summary.json:391-392). Full list: hero-fold.md.
- Figure 10's DeepSeek-R1 full restart, now 9551528's default arm: relaunch 53.7 s, weights 61.5 s, KV sizing and
  two graph captures 114.2 s, total 229.5 s (design/data/hero_restart_phases.csv, from
  logs/hero-default-restart-9551528/measured/restart.json and 02_measured_restart/server.rank0.log). The earlier
  sample 9509779: 265.6 s and 28% failed (logs/.guard/hero_restart_phases.csv.before-0230; SOURCES.md:269).
- Vectorized placement planner end to end (f38a8d59ff, job 9554909, against 9551777 on 79dc3673bb; same spec,
  separate node sets, n = 2, medians from logs/readout-9554909.csv and readout-9551777.csv): DeepSeek-R1 offline at
  2048, kill to commit 2.04 -> 1.54 s for one lost rank and 2.89 -> 2.10 s for a node; kill to first token
  3.81 -> 3.36 s and 4.51 -> 3.91 s; rejoin transaction 0.41 -> 0.41 s and 0.75 -> 0.73 s.
- Slide 27, the KV cache a node-process loss leaves (Figure 13's own job, earlier build): rank 2's quota went
  from 56,136,564,736 to 43,184,553,984 bytes, a 23% cut (52.3 to 40.2 GiB), with 354 experts (9,164,554,240
  bytes) loaded; logs/opt2-matrix-9500879/r1_offline/server.node0.log:468998. KV size 35,136 bytes per token
  (:4661), so 1.23 M tokens are left and a full batch of 128 x 2,304 = 294,912 tokens is 24% of them: "about a
  quarter", "about four full batches". Rank 2's startup quota was 57,344,524,288 bytes, 53.4 GiB (:27378). The old
  "9 to 12%" came from 9403565.
- Slide 25 and doc item 21, weight loading in job 9551528 (`total_model_loading_seconds` per rank): FT first launch
  127.6-129.8 s (opt2-openloop-9551528/server.node3.log:2963, node0.log:3129), lone replacements 118.6-137.2 s
  (node2.log:5833, node1.log:6782), node-loss replacements 86.4-115.1 s (node2.log:8825, :9290), FT off 60.5-61.3 s
  (hero-default-restart-9551528/02_measured_restart/server.rank6.log:408, server.rank0.log:467). The old 158 s is
  job 9488337 (design/data/replacement_startup_phases.csv:2-4). Analysis: logs/outlier-r1-weight-load.md.
- Doc item 20, the restore's phases on the same line: back 559 ms (mapping only, eplb_expert_restore.py:946 at
  79dc3673bb), load 761 ms (the weight copies, :964, about 12 GB/s), install 5 ms (:969).

### Durable rows, 08:12 PT (raw path, commit, n, metric and window)
- Job 9562188 (slide 25 extra, doc :188), DeepSeek-R1, commit 79dc3673bb (`opt2-restart-cache-9562188/commit.txt`),
  one FT-on launch of 16 ranks and one replacement. Metric `total_model_loading_seconds`, the first value per
  rank: FT-on launch median 126.7 s over 16 ranks (`ft-crash/server.node*.log`); rank 0's phases
  weight_population 80.4 s and checkpoint_finalization 27.2 s; the replacement 81.4 s weight_population, 0 s
  finalization. FT off (`r1/00_first`, `01_local`, `02_nfs`, `server.rank*.log`, n=1 launch each): first launch
  median 60.2 s (rank 0 60.94 s), restarts 53.2 s local (rank 0 53.55 s) and 54.4 s NFS. The NFS restart's
  kill to first answer is 213.9 s (`opt2-restart-cache-9562188.out:98`).
- Job 9561449 (the restart-cache table's rerun row, talk.py:838, doc :188), MiniMax-M3.1-Flash, commit e1e2f12d6e: 79dc3673bb's parent,
  which differs only in `mla_decode/throughput_2cta/resources.py` and `tasks.py`, so the doc does not call it the
  final build. FT-off restarts in the order local, nfs, nfs, local, local, nfs, n=3 per arm; metric kill to
  first answer per step (`opt2-restart-cache-9561449/m31/steps.jsonl`, 6 rows): means 271 s local, 581 s NFS.
  FT-on crash cell with node-local caches: 0 of 66,048 requests failed (the job's .out summary).
- Job 9561454 (slide 25 extra), MiniMax-M3.1-Flash, commit 79dc3673bb, one rank crash (rank 5) at 512 in
  flight: kill to commit 1.038 s, to first token 1.444 s, post-resume stall 0.455 s (the largest inter-chunk gap
  in the 30 s after the first token, readout_failover.py:48), 0 compiles (`cute-stall-probe-9561454.out:101`);
  the rejoin's transaction 0.496 s, client gap 0.839 s, 2 compiles on rank 5 for 0.322 s (:103); a fresh
  server's first 1,024-token point at 16 requests, TTFT max 3.927 s, 0 compiles (:81). n=1 per measurement.
- Job 9559437 (slide 28's second run, MORNING), DeepSeek-R1 open loop with EPLB off, commit 79dc3673bb
  (`opt2-openloop-9559437/commit.txt`), three rank crashes a minute apart, one run (`readout-9559437.csv`):
  kill to commit 1.546, 1.508, 1.459 s; kill to first token 2.036, 2.036, 2.019 s; rejoin transaction 0.313,
  0.437, 0.318 s; 0 of 45,792 requests failed.
- Job 9563182 (MORNING's planner bullet; cited nowhere in the deck or doc), added 08:45 PT: DeepSeek-R1 with
  online EPLB on four fixed nodes (nvl72101-T12, T13, T14, T18), one four-rank node loss per arm, arms in the
  order a b b a with a = 79dc3673bb (old planner) and b = f38a8d59ff (vectorized). Metric: the failover's
  `"plan"` phase in ms from each arm's SUMMARY line in `planner-pair-9563182.out`: 1-a 215.5 (:33), 2-b 44.0
  (:87), 3-b 42.0 (:141); kill to commit 3.206, 3.166, 2.618 s (:34, :88, :142); 0 failed requests in each.
  4-a deployed 08:05:45 and was killed by the job's time limit at 08:14:10 before its fault, so the pair is
  unpaired: n = 1 old, 2 new.
- Hero pair 2, 9558544 (added 09:21 PT; slide 5 notes and the doc's Figure 2 caption cite it as the second
  pair): FT 79dc3673bb and default 5a75d47400 on nvl72161-T[09,12-14] (sacct; hero-paired-9558544.out:3), not
  pair 1's nvl72129-T[09-12]; the header of logs/hero-pair-9558544.csv names pair 1's nodes by mistake.
  logs/readout-9558544.csv:2-6 (tools/readout_failover.py): five faults as in 9551528, first token after the
  two crashes 2.660 and 2.272 s, 0 failed of 130,664. Rejoin 290.159 and 360.281 s after the kill, crashes at
  0 and 63.591 s (logs/hero-pair-9558544_events.csv), so 290.2 and 296.7 s after each crash, against 207.3 and
  204.8 s in 9551528. Default: first token 228.230 s after the kill, 9,536 of 40,204 failed, 23.7%
  (hero-pair-9558544-readout.txt). 14-GPU window, the same rule as hero-review.md's 41,794.9 for 9551528 (bins
  from 45 s after the second crash to the first rejoin): bins 410-580, 18 bins, 42,638.6 tok/s, 670.8 in
  flight; median end-to-end latency of ok requests 11.16 s from first send + 60 s to the kill against 16.31 s
  in the window, 1.46x (9551528 by the same rule: 11.09 and 16.28 s, 1.47x).

- Figure 11's full restarts with fault tolerance off, every cache on each node's local disk, medians of three
  restarts: DeepSeek-R1 relaunch 48.2 s, weights 76.8 s, KV sizing and graph captures 112.0 s, total 237.0 s
  (design/data/r1_local_restart_phases.csv, job 9588650, tools/restart_cache_phases.py,
  logs/bench-audit/restart_9588650_restart.csv); MiniMax-M3.1-Flash 47.9, 47.8 and 140.7 s, total 236.4 s
  (design/data/m31_local_restart_phases.csv, job 9588651, logs/bench-audit/restart_9588651_restart.csv).
  hero_restart_phases.csv (9551528) stays the source of Figure 2's single restart.
- Failover phases, rejoin phases and lifecycle charts (failover_phases_final.csv, rejoin_phases_final.csv,
  rejoin_phases_final_cells.csv, lifecycle_final.csv): logs/bench-audit/rebuild_final.py --jobs 9588753 9588754
  9588755 with logs/bench-audit/rebuild_final.patch (readout rows keyed by case; an even-n bar averages the two
  middle faults), run Dec 4 08:13 PT. Every failover cell has n = 3 and its bar is the median fault. EPLB off:
  DeepSeek-R1 crash 2.195 s and node-process loss 2.987 s, MiniMax-M3.1-Flash 1.598 and 1.775 s, as in
  logs/bench-audit/bd_pooled_n3_check.md:47-54. Lifecycle: means of three faults per kind, jobs 9551781 and
  9588753 (DeepSeek-R1), 9551782 and 9588755 (MiniMax-M3.1-Flash).
- Healthy cost per EPLB mode (slide 27 and the doc's second healthy-cost table): figs/healthy_cost.py FINAL_RUNS
  and final_deltas() over logs/opt-3arm-<model>-<mode>-g16-<job>/summary_3arm.json, eight pairs per cell (six for
  MiniMax-M3.1-Flash with offline EPLB), 0 failed. DeepSeek-R1 off 9587696 and 9588347, offline 9587697 and
  9591467, online 9587698, 9600747 and 9600748; MiniMax-M3.1-Flash off 9588645, 9588652, 9597987 and 9597988,
  offline 9593172, 9593174 and 9598190, online 9593173, 9593175, 9598067 and 9599242. Left out as faulty runs:
  9591468, whose first default run at 128 requests per GPU ran 15% slow (logs/bench-audit/overnight_anomalies.md
  section 7), and 9600103, whose second fault-tolerant run at 32 per GPU ran 2.3% slower than its three sibling
  runs over the whole window (logs/bench-audit/healthy_cost_6cell.md, Dec 4 08:17 note). Step-time profiles:
  tools/stall_check.py <job log dir>.
- Scaling, DeepSeek-R1 with EPLB off, one rank killed at 8, 16 and 32 GPUs: job 9591514,
  logs/bench-audit/readout-9591514-dep{8,16,32}.csv; kill to commit 2.16, 1.61 and 1.33 s, 0 of 259,584 failed.
- Rejoin pause on the final build: design/data/appendix_rejoin_final.csv (07:05 Dec 4), every readout including
  9560035 and 9588753 to 9588756.
