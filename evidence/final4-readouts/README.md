# final4 benchmark suite (built 2026-11-28, not submitted)

Generator: `gen_final4.py --install-env FILE [PACK...]` writes `packs/<PACK>.json`, `packs/<PACK>.preflight-cases.txt`,
`configs/` and `submit-<PACK>.txt`. Dry runs here used `logs/freeze-final2/install.env` (F_TAG 3306c2bc75) as the stand-in.

**Before submitting:** once `logs/freeze-final4/install.env` exists, run
`/usr/bin/python3 gen_final4.py --install-env $W/logs/freeze-final4/install.env`. This rewrites the packs and the submit
lines with the new F_TAG and env. Refresh the test tree to that F_TAG, then re-run each dry run:

- W1: `WAVE_S=21 STEP_S=0.033 DRY_RUN=1 bash $W/tools/final-restart/bench_pack.sh.v16 packs/W1.json --install-env E`
- the other packs: the same command with `final-cascade/bench_pack.sh.v10`

Submit only if rc is 0 and there is no REFUSE.

## Packs

| Pack | Launcher (harness) | Nodes | QOS | --time | Longest shard est | Node-h reserved / expected |
|---|---|---|---|---|---|---|
| W1 | final-restart/bench_pack.sh.v16 (fin4h) | 44 = 11 x 4 | short | 120 | 88 (shortest 75) | 88.0 / 57.4 |
| CASCADE | final-cascade/bench_pack.sh.v10 (fin4f) | 4 | short | 85 | 59 | 5.7 / 3.9 |
| DEP32 | final-cascade v10 (fin4f), segment 8 | 16 = 2 x 8 | short | 115 | 84 | 30.7 / 22.4 |
| DEP64 | final-cascade v10 (fin4f), segment 16 | 16 | normal, `--deadline=2026-11-30T06:00:00` | 100 | 70 (unmeasured) | 26.7 / 18.7 |
| DEP64-MAIN | final-cascade v10 (fin4f), segment 16 | 16 | normal, same deadline | 60 | 38 (unmeasured) | 16.0 / 10.1 |
| Total | | | | | | 167.1 / 112.5 |

`--time = ceil5((longest est + 13) / 0.85)`. W1's shards are 88, 85, 88 and 75 min (8 P1 shards), a spread of 13 (at most 20).

## Submit order

1. W1, in short slot 1. KV-PREEMPT and DS auto-vs-fence each run first in their own shard (`R1.KP.prefill` and
   `RD.EPLB.A2A` cases 0-3, behind the eplb kill).
2. DEP64, then DEP64-MAIN, on QOS normal. They are outside the short QOS limit and can queue at once. The deadline makes
   Slurm drop a job that cannot end by Mon 06:00 PT.
3. DEP32, in short slot 2. When it ends, CASCADE goes in the same slot.

## Shards and pre-registered rules (fixed before data; changing them requires the user)

On top of every rule below, each case must pass the launcher's own verdicts (rc 0, the declared loads served, recovery
and rejoin back at N where a failure is declared). A readout's FAIL makes its case invalid: no claim is made from it.

### W1 / R1.KP.prefill (88 min)
- Case `online-ft-kvtight-nohost-l256` is KV-PREEMPT. Config `r1-ft-online-kvtight-nohost.yaml` (max_tokens 400000,
  host_cache_size 0), loads 256x12288 and 32x5632, one node loss.
  - Validity (`tools/final-checks/kv_preempted.py`, judge at :60): the sum of "P requests preempted" over the loss
    generation's restore lines must be > 0.
    - Source: main's FT restore line at `tensorrt_llm/_torch/pyexecutor/rank_failure_memory.py:322-327` (preempt loop
      :293-331), at 3306c2bc75. The readout regexes are at kv_preempted.py:32-36.
  - Verdict PASS: preempted > 0.
  - Otherwise FAIL with one of:
    - NO_PRESSURE: the KV in use at the kill fit the new quota; invalid, no claim.
    - ANOMALY: KV in use > new quota, yet 0 preempted. This is a product lead, not a harness fault; see the last section.
    - MISSING: no restore line.
  - Main's scheduler logs preemption only at debug (`scheduler_v2.py:2741`, "[V2Scheduler] Preempting request"). The
    per-iteration counters `suspended_requests`/`resumed_requests` (`kv_cache_stats.py:131-132`) are not collected by
    the harness. So the readout covers the FT restore path only.
- Case `none-ft-killprefill` is a mid-prefill kill: an R1 none crash with `env:TLLM_TEST_KILL_KIND=prefill`.
  - Validity (`phase_kill.py`, judge at :31, regexes at :26-27): there is a `WIDEEP_SELF_KILL ... kind=prefill` line
    (failure_hook.py:135), no kill or patch of another kind, and no `WIDEEP_FAILURE_HOOK_ERROR`.

### W1 / RD.EPLB.A2A (85 min)
- Case `online-ft-killeplb` is a kill mid online-EPLB update: an R1 online node loss with
  `env:TLLM_TEST_KILL_KIND=eplb_update`.
  - Validity: phase_kill with kind=eplb_update.
- DS auto-vs-fence all-to-all, run in the order auto-0, fence-1, auto-2.
  - Setup: DeepSeek main config `ds-main-none.yaml`. The generator asserts by YAML key that it has no FT and no
    low-precision combine. Load 32x5632, repeats 2.
  - The fence arm sets only `TRTLLM_NVLINK_ONE_SIDED_A2A_SYNC_PROTOCOL=fence`. The auto arms set neither that nor
    `..._FORCE_CFT`.
  - Preflight check (dry run, `preflight_pack.py.v8` / `effective_env.py`): "arms differ only in the compared variable".
    The auto arms resolve to env {}, protocol auto, sentinel-capable; fence resolves to {SYNC_PROTOCOL: fence}.
    Precedence comes from `get_sync_protocol`, `nvlink_one_sided.py:98-129`.
  - Validity (`sentinel_logged.py`, judge at :76, regexes at :30-31):
    - every auto rank logs the selection line (`nvlink_one_sided.py:873-878`) and none logs the disabled line (:831-835);
    - the fence arm logs no selection line;
    - and `client_cpu.py` (judge at :69) reports the client CPU at ≤ 50%.
  - Report: per load, Δ = (mean of the two auto launches − fence) / fence for median tok/s and TPOT p50/p99. The noise
    floor is the auto-0 vs auto-2 difference. Claim a difference only if |Δ| exceeds it.

### W1 / R1.SOAK.none (88 min)
- Case `none-ft-soak10`: 10 crash cycles in one boot. Seeded distinct ranks are drawn from 4-15, `cycle_hold_s=60`.
  - Validity (`soak_drift.py`, judge at :67): all 10 cycles record a rejoin and a hold end, with a memory sample from every
    node before each hold end.
  - Report, never a validity condition: per-cycle GPU memory used and host Shmem/AnonPages//dev/shm, sampled every
    30 s by task.sh `mem_sampler` (fin4h :1061-1068). The least-squares slope over cycles 2-10 is reported, with
    DRIFT_FLAG when a GPU slope is > 64 MiB/cycle or a host slope is > 256 MiB/cycle.
  - Product pass: 10/10 back at N and no DRIFT_FLAG.

### W1 / R1.P1.{none,offline}.{0..3} (75 min each, 8 shards)
- Healthy P1, R1 EPLB none and offline. Loads are 128x10240 (throughput) and 4x320 (ITL), one launch per arm.
- Per shard the order is F0 F1 M0 F1 F0 (even shards) or F1 F0 M0 F0 F1 (odd shards). This gives n = 8 F0, 8 F1 and 4 M0
  launches per mode, interleaved on the same nodes.
- Validity: `client_cpu_cases.py` checks every case's client CPU ≤ 50%.
- Report per mode and arm: median and min tok/s at l128, TPOT p50/p99 at l128, ITL at l4.
- Pass rules:
  - FT on ≈ FT off: median(F1)/median(F0) ≥ 0.98 at l128, and TPOT p50 F1/F0 ≤ 1.02.
  - FT off = main: median(F0)/median(M0) ≥ 0.98.
  - The within-arm spread (max − min over n) is reported as the noise floor.
- Off in measured launches:
  - The profiler.
  - Per-rank dispatch counts. The only existing switch, `EXPERT_STATISTIC_ITER_RANGE` (expert_statistic.py:20,73),
    syncs with `.cpu()` in moe_scheduler.py:766-767 and does not record CUDA-graph decode replays.

### CASCADE (59 min)
- Case `online-ft-cascade-16-12-11`, R1 online.
  - `cycles=12:crash,13:crash,14:crash,15:crash,9:crash cascade=1 hold=1`: one node's 4 ranks, then 1 rank of another node.
  - Each crash comes after the previous commit, so the survivors go 15 → 14 → 13 → 12 → 11. One release frees all 5 held
    replacements, back to 16.
- Pass: every cycle commits, the release rejoins all 5, and the load serves to the end.
- A simultaneous 16 → 12 → 11 (4 ranks in one failure) is not expressible yet; see "Harness gaps".

### DEP32 (84 min) and DEP64 / DEP64-MAIN
- R1 EPLB none: healthy, node loss (4 ranks, external join), rejoin. Loads are scaled to world size: `CxN` with N = C × world × waves
  (C = 32 at 11 waves, C = 128 at 5 waves; DEP64: 32x22528, 128x40960).
- DEP32 runs 2 shards of 8 nodes in AB/BA order (main, FT) on the same nodes.
- DEP64 holds FT only. DEP64-MAIN is the main anchor, a separate job, because main + FT on 16 nodes exceeds fin4f's
  hard-coded WALL=120.
  - Caveat: DEP64's FT-vs-main comparison is across two jobs, possibly on different nodes. Report it as indicative.
  - DEP64's step estimates (setup 10, main 28, ft_launch 24, failure 36) are extrapolated from DEP32 9391884 (24/18/32),
    not measured.
- Pass: the launcher's verdicts (recovery, back at N); FT healthy tok/s vs main reported per load.

## Multipliers (each questioned)
- KV-PREEMPT and DS auto-vs-fence: n = 1 and n = 3 launches. These are validity gates, not distributions; a second
  KV-PREEMPT costs 40 min for no new information.
- P1: 2 modes × 4 shards. n = 8 per FT arm gives a usable median and min. M0 at n = 4 is enough for the anchor.
  EPLB online is left out, because P1 measures the healthy path and offline already covers the redistributed placement.
- Soak: 10 cycles × 60 s hold. A slope over 9 points; a shorter hold still reaches the steady load (load runs past every
  event, as preflight checks).
- DEP: one model (R1), one EPLB mode (none), one failure kind (node). DEP32 n = 2 (AB/BA); DEP64 n = 1.

## Readout files (new, read by no running job)
`tools/final-checks/{kv_preempted.py, phase_kill.py, soak_drift.py, client_cpu_cases.py}`; each has `--self-test`
(PASS). On real data:
- kv_preempted on WAVEA2 b (pack-WAVEA2-9411358) gives ANOMALY.
- soak_drift on the same case parses mem-*.log (1 cycle, PASS).
- phase_kill correctly FAILs that case's decode kill when prefill is wanted.

## Harness gaps (what the launchers cannot do; smallest change, not applied)
1. **16 → 12 → 11 in one failure.** The cycles regex at `final-cascade/task.sh.v4p-fin4c:1424` (and fin4h :1562) takes one
   rank per crash. The parser at :1268-1272 already builds per-rank kinds and `+`-joined losses.
   - Change: `proposals/task.sh.v4p-fin4d.cycles-multirank.patch` (regex and message only, bash -n OK). It needs a new
     SWAPS/pins entry and a v11 launcher copy.
2. **FD/thread drift.** `mem_sampler` records memory only.
   - Change: `proposals/task.sh.v4p-fin4i.mem-fds-threads.patch` appends `fds=`/`threads=` summed over the node's
     tensorrt_llm processes. soak_drift.py already reports these when present (flag at > 8 files or > 4 threads per cycle).
3. **Mid-rejoin kill.** failure_hook has no rejoin kind (decode|stop|prefill|eplb_update).
   - Smallest change: a fin4f client option on the cascade path that fires the next trigger D seconds after the release,
     instead of after the commit (D < the rejoin time). No product code.
4. **Token identity and GSM8K in the same warm boot as the loads.** There is no `token_identity` key, and gsm8k is a
   separate case mode.
5. **Main-scheduler preemption counter.** Only a debug log exists (scheduler_v2.py:2741). The harness could collect the
   iteration stats' `iterSuspendedRequests` (kv_cache_stats.py:236-237).
6. **Per-rank dispatch counts under CUDA graphs.** Not recorded by any existing switch.
7. **DEP64 main + FT in one shard.** Needs `pack_gen.py.v3`'s WALL to follow the QOS (240 for normal).

## Product lead found while building (raise with the user)
In WAVEA2 b, the survivors' KV quota shrank 15.05 → 3.41 GB. At the kill, rank 0 had 245,376 cached tokens (~9.22 GB at
37.6 kB/token), yet 0 requests were preempted.
- `resize_gpu_quota` (kv_cache_manager_v2.py:9359) succeeded while requests were suspended.
- `_resume_after_rebalance` ignores resume_request's False return (py_executor.py:8322-8323).

KV-PREEMPT may show ANOMALY again for that reason.

## Change 16:45 PT (lead, before any data)
KV-PREEMPT dropped from W1: recovery frees every interrupted request's KV cache before the survivors' quota shrinks
(rank_failure_recovery.py:751 `_recompute_interrupted_requests`, then :889-892 `kv_cache_shrunk_by` at 3306c2bc75), so the
restore's "requests preempted" count is 0 by design (WAVEA2 b: quota 15.05 -> 3.41 GB, cached_kv_tokens 0 after the
restore; audit agent 67427880). Its shard is now R1.PREFILL.kills = offline node-loss mid-prefill + none crash
mid-prefill (validity phase_kill on both); est 77. W1 dry run re-done: rc 0, no REFUSE.

## Gates and DEP64S (2026-11-28 18:50 PT; user rules, permanent)
New files only; the v10 path (bench_pack.sh.v10, preflight_pack.py.v4, pack_cases.py.v4, pack_gen.py.v3,
bench_pack_node.sh.v5) is byte-identical (sha256 checked before and after).
- `tools/final-cascade/preflight_pack.py.v5`: refuses a pack without `pack_kind`; unless `pack_kind` is `harvest`,
  every case line pack_cases.py.v4 renders needs `seed=<existing file>` (a seed pinned in `pins.tactic_tables` must match
  its sha256); a missing seed file is OPEN only under `--allow-open-pins` (dry runs); segment >= 16 needs
  `"contiguous": true` in the pack.
- `tools/final-cascade/pack_gen.py.v4`: v3 with the wall per QOS (short 120, normal 240) and the same contiguous rule.
- `tools/final-cascade/bench_pack.sh.v11`: v10 with preflight_pack.py.v5, `--time` <= 120 (short) / 240 (normal), and
  under sbatch the job's QOS must be the pack's.
- `tools/sbatch_clean.sh` (edited in place, backward compatible): refuses `--segment=N` / `--segment N` with N >= 16
  and no `--contiguous` (exit 2, nothing submitted).
- gen_final4.py: `pack()`/`write()` take optional `launcher`, `time_min`; `--contiguous` goes in the submit line only for
  a pack recording it; `dep_cfg` no longer rewrites an unchanged config. Every other pack's JSON and submit line
  unchanged (sha256 checked). Regenerating another pack changes its `gen.plan_sha256` (this file's sha256) only.

Self-test (scratch copies of DEP32S/DEP64S, real-run mode; `sbatch` stubbed first on PATH):
```
preflight_pack.py.v5
  A-nokind (DEP32S, no pack_kind)      REFUSE pack_kind declared                                   rc=1
  A-unseeded-final (one line unseeded) REFUSE seeded: R1.DEP32.none.node.1/none-main: 0 seed= tokens rc=1
  A-unseeded-harvest (same, harvest)   PASS seeded: pack_kind harvest may run unseeded             rc=0
  A-good-final (DEP32S as is)          PASS seeded, PASS contiguous, tools/preflight.py PASS       rc=0
  B-seg16-nocontig (DEP64S, no flag)   REFUSE contiguous (and pack_gen.py.v4's rule)               rc=1
  DEP64S before its table exists       REFUSE seeded: seed file .../r1-none-dep64.json does not exist rc=1
sbatch_clean.sh
  --segment=16 / --segment 16 / --segment=32, no --contiguous   REFUSED ... (nothing submitted)    rc=2
  --segment=16 --contiguous; --segment=8; --segment=4           passed to sbatch (stub)            rc=0
bench_pack.sh.v11 DRY_RUN=1
  DEP64S with normal --time 250        DRYRUN REFUSE: pack --time 250 min > the normal QOS's wall 240 min  rc=4
  DEP64S with qos short (--time 150)   DRYRUN REFUSE: pack --time 150 min > the short QOS's wall 120 min   rc=4
  A-nokind                             DRYRUN REFUSE: preflight_pack failed (pack_kind)                    rc=4
  DEP64S (normal, --time 150)          rc 0, no REFUSE (dryrun-final4-DEP64S.txt)
```

DEP64S (`gen_final4.py --install-env ... DEP64S`): one 16-node shard R1.DEP64.none.node.0, R1 EPLB none, AB on the same
nodes: DEP64-MAIN's main line (l32 + l128) then DEP64's FT line (l32 + l128, node loss of ranks 44-47 (node 11), rejoin);
the generator asserts both lines equal those packs' lines before seeding. pack_kind final, every case
`seed=logs/part2-v4/configs/tactics/r1-none-dep64.json`, qos normal, `--segment=16 --contiguous`, `--time=150`
(rule minimum 135), est 98 = setup 10 + main 28 + FT healthy 24 + failure 36; node-h reserved 40.0, expected 26.1.
Table: NOT built. 9417647 (DEP64-MAIN) COMPLETED in 15 min with verdict INVALID. Its only case, 01-none-main, failed
to start at 18:54: on rank 1, during warmup/autotuner shape num_tokens=8192, `RuntimeError: Can't allocate profile
workspace for MoE GEMM profile`. Its autotuner.json (64 ranks x 82 per-rank keys + 109 shared) was cut off mid-tuning,
so its coverage is unknown and it is not a table source. DEP64S stays at the placeholder pin: dry run rc 0 with the
seed OPEN; a real run refuses (seeded gate) until r1-none-dep64.json exists.

## VERIFY28B, the closing pack (2026-11-28 20:05 PT; built and dry-run, not submitted)
Two jobs, because no single launcher runs all five shards:
- fin4h (bench_pack.sh.v16/v17) pins `gsm8k_pass.py.v4`. That version requests logprobs, which one-model MTP refuses
  with HTTP 400, and it has no MiniMax chat template. Both are fixed in fin4f's v7 (SWAPS-fin4f.txt:1-2). So the GSM8K
  token-identity shards run on fin4f.
- fin4f (bench_pack.sh.v11) has no client-CPU recording (bench_pack_node.sh.v6) and no validity-readout stage, and
  its task.sh has no `mem_sampler`. So the P1 and soak shards run on fin4h.

| Job | Launcher (harness), rules | Shards | QOS | --time | est (min..max) | Node-h reserved / expected |
|---|---|---|---|---|---|---|
| VERIFY28B-A | final-cascade/bench_pack.sh.v11 (fin4f), pack_gen.py.v4 | 2 x 4 nodes | short | 80 | 52..55 | 10.7 / 7.1 |
| VERIFY28B-B | final-restart/bench_pack.sh.v17 (fin4h), pack_gen.py.v7 | 3 x 4 nodes | normal, `--deadline=2026-11-30T06:00:00` | 140 | 85..105 | 28.0 / 18.3 |

Both jobs are pack_kind final, and every case line is seeded with the table final2/W1 pinned for its model and mode
(sha256 checked by the seeded gate): r1-online.json (24c914f8), ds-online.json (d25fbb5c), ds-none.json (278ae6a7),
r1-none.json (c13f2de1). The `.ft-never-served` variants are not used. Submit lines: `submit-VERIFY28B.txt` (both),
`submit-VERIFY28B-A.txt`, `submit-VERIFY28B-B.txt`. Dry runs (`dryrun-final4-VERIFY28B-{A,B}.txt`): rc 0, no REFUSE.
Every other pack and submit file is byte-identical (sha256 checked).

Why QOS normal for B: the soak needs min=95 (below). Any min= >= 85 gives `ceil5((10 + min + 13) / 0.85)` > 120, so B
cannot fit the short wall without cutting the soak. Spread: 105 - 85 = 20, inside the rule. fin4h also releases a finished
shard's nodes at once (`release_nodes`; W1 9416474's sacct shows the RESIZING steps).

New files (no existing file edited; gen_final4.py got one block at the end):
- `tools/final-restart/pack_gen.py.v7`: pack_gen.py.v6 (sha256 pinned), with `--time` judged against the QOS's wall
  (short 120, normal 240) instead of a fixed 120.
- `tools/final-restart/preflight_pack.py.v9`: v7 for pack_gen.py.v7 packs, plus final-cascade preflight_pack.py.v5's
  three gates (pack_kind, seeded, contiguous) over the case lines tools/final/pack_cases.py.v3 renders. It is v9 because
  `tools/final-checks/preflight_pack.py.v8` exists.
- `tools/final-restart/bench_pack.sh.v17`: v16 with preflight_pack.py.v9 underneath final-checks' v8, `--time` <= the
  QOS's wall, and the job's QOS required to be the pack's.
- Negative checks: B as short gives `DRYRUN REFUSE: pack --time 140 min > the short QOS's wall 120 min` (rc 4). B with
  one unseeded line gives `REFUSE seeded: DS.P1.none.0/none-ftoff-0: 0 seed= tokens` (rc 1).

### Shards and pre-registered rules (fixed before data; changing them requires the user)
Each case must also pass its launcher's verdicts (rc 0, the declared loads served; for a failure case, the commit, the
rejoin and back at N). A FAIL in a validity readout makes the case invalid: no claim is made from it.

**VERIFY28B-A / R1.TID.online (est 55) and DS.TID.online (est 52): token identity across a node loss, FT arm.**
- The case lines are GSM-S's FT lines. The generator asserts they are byte-equal to packs-final2/GSM-S.json R1.G.0 and
  DS.G.2.
  - R1 EPLB online uses r1-ft-online.yaml with plain prompts.
  - DS (MiniMax-M3.1-Flash with its DSpark drafter config) uses ds-ft-online.yaml with chat prompts.
  - Both run 1319 questions, `gsm8k_passes=8`, `node_windows=1x8`, one seeded node loss, `join=external
    join_via=operator`.
  - P1 is 8 healthy passes, P2 is 8 passes at N-4, then the rejoin, then P3 is 8 passes back at N.
- Pass (final2's rule, plan.md wave 2): CORRECTNESS_VERDICT PASS. That requires P2 vs P1 and P3 vs P1 non-inferior at
  -0.5 pp, paired per question on strict-match, and no BAD answer.
- Reported, not judged: the number of questions whose answer text differs between P1 and P3 (and P1 vs P2), when the
  readout records it. Byte identity of the outputs is not the rule: final2 never judged it, and batched greedy decoding
  is not bit-reproducible across batch compositions even when healthy.
- Readout after the job (the in-job verdict is fin4f's verifier, which misses the rejoin key). The pinned
  gsm_check.py.v4h needs a main case and job-script layouts, so use `tools/final-cascade/gsm_check.py.v4q`: the same
  rule, judged on the FT case alone when there is no main case (P2 - P1 and P3 - P1, same t level), plus pack layouts
  (the harness check uses `--pins` and the nodes' "pinned ok" lines). One verdict per shard (model):
  ```
  R=logs/pack-VERIFY28B-A-9419232; for s in s0 s1; do C=$R/$s/g0/01-online-gsm8k-ft
    PYTHONPATH=$R/harness/final python3 -B tools/final-cascade/gsm_check.py.v4q check --ft $C \
      --expect-commit 28b978bae3 --k 8 --pins tools/final-cascade/part2-pins-fin4f.sha256 > $C/correctness-v4q.txt; done
  ```

**VERIFY28B-B / R1.P1.online.0 and DS.P1.none.0 (est 85 each): healthy P1, no failure hook.**
- R1 EPLB online and DS EPLB none.
- Arms run in the order F0 F1 M0 F1 F0, the same nodes, one launch each. They are W1's `p1_lines` construction: the
  generator asserts that for R1 at min=13 it reproduces W1's lines in every mode. Loads are l128 (R1 128x10240, DS
  128x8192 at its 4 waves) and the l4 ITL row (4x320).
- No failure token is on any line (checked: no cycles=, losses=, kill_after_steps=, node_windows= or kill env).
- min=15 instead of W1's 13. W1's R1-none P1 cases took 9.8-13.2 min, and EPLB online and DS start about 2 min later
  (LAUNCH 18 vs 16).
- Validity: `client_cpu_cases.py`, client CPU <= 50% in every case.
- Report and pass rules are W1 P1's, with n = 2 F0, 2 F1 and 1 M0 per model and mode:
  - median(F1)/median(F0) >= 0.98 at l128, and TPOT p50 F1/F0 <= 1.02;
  - median(F0)/median(M0) >= 0.98;
  - ITL at l4 is reported. The within-arm spread is reported as the noise floor.

**VERIFY28B-B / R1.SOAK.none (est 105): 10-cycle soak.**
- The line is W1's `none-ft-soak10` with only min= changed (78 -> 95): same ranks
  `12,6,15,5,11,10,14,9,13,8`, same kill draw, `cycle_hold_s=60`.
- min=95 comes from W1 9416474 s2's result.json:
  - kill 1 came at launch + 16.4 min and kill 10 at launch + 78.1 min (cycle periods 322-448 s);
  - kill to rejoin took at most 369 s, plus the 60 s hold, so the 10th hold end lands near launch + 85.2 min;
  - 95 leaves about 10 min of margin. W1's min=78 ended the client at kill 10, so only 9 of 10 cycles rejoined.
- Validity: `soak_drift.py`, all 10 of 10 cycles record a rejoin and a hold end, with a memory sample from every node
  before each hold end.
- Report as W1. Product pass: 10/10 back at N and no DRIFT_FLAG. W1's 9-cycle run flagged host AnonPages at
  +789 MiB/cycle on node 0; this run either confirms or clears that.

### VERIFY28B-B split into B1 and B2 (2026-11-28 20:08 PT, user direction; VERIFY28B-A submitted as 9419232)
The P1 shards stay on the short QOS; only the soak goes to normal. Both run on the same launcher
(final-restart/bench_pack.sh.v17, fin4h, pack_gen.py.v7) under the same rules, with nothing relaxed. The shards' case
lines, steps and validity are VERIFY28B-B's (the generator asserts this). VERIFY28B-B itself is superseded; do not
submit it.

| Job | Shards (est) | QOS | --time | Node-h reserved / expected |
|---|---|---|---|---|
| VERIFY28B-B1, 8 nodes | R1.P1.online.0 (85), DS.P1.none.0 (85) | short | 120 = ceil5((85 + 13) / 0.85) | 16.0 / 11.3 |
| VERIFY28B-B2, 4 nodes | R1.SOAK.none (105) | normal, `--deadline=2026-11-30T06:00:00` | 140 | 9.3 / 7.0 |

Dry runs (`dryrun-final4-VERIFY28B-{B1,B2}.txt`): rc 0, no REFUSE. Submit lines are in `submit-VERIFY28B-B1.txt` and
`submit-VERIFY28B-B2.txt`. Every other pack and submit file, including VERIFY28B-A/B's, is byte-identical (sha256
checked). The pre-registered rules above apply unchanged.

## INFLIGHT, GSM8K with the requests in flight at each node loss (2026-11-28 20:52 PT; built and dry-run, not submitted)
VERIFY28B-A fires its node loss under a synthetic loss-load and starts the GSM8K passes only after the commit, so no
GSM8K request is in flight at the kill. INFLIGHT fires each loss inside a GSM8K pass. It uses harness fin4j
(`tools/final-cascade/SWAPS-fin4j.txt`, pins `part2-pins-fin4j.sha256`) and launcher `final-cascade/bench_pack.sh.v18`
under rules pack_gen.py.v4. The case lines are VERIFY28B-A's FT lines with four changes: `node_windows=Wx1`,
`gsm8k_passes=W`, `node_windows_inflight=1`, and no `kill_after_steps=`.
- Per window w: the pass I.w<w> starts at N (into `<case>/gsm8k_inflight.json`, so gsm_check.py never sees it). 20 s
  after its first request, and once at least 32 of its requests are in flight, the trigger fires. Then come the commit,
  the rest of the pass at N-4, one P2 pass, the release and the rejoin. P1 and P3 are W passes each.
- `node_windows[w]` records `kill_unix` (the victims' own stamp), `inflight_pass` and `trigger_progress`.

| Job | Shards (est) | Losses per launch | QOS | --time | Node-h reserved / expected |
|---|---|---|---|---|---|
| INFLIGHT, 8 nodes | R1.INF.online (60), DS.INF.online (59) | 3 (every node but node 0) | short | 90 | 12.0 / 7.9 |
| INFLIGHT-W2, 8 nodes | R1.INF.online (51), DS.INF.online (50) | 2 | short | 80 | 10.7 / 6.7 |

The `min=` values come from measured phases (gen_final4.py's INFLIGHT block): passes from 9419232, the rejoin from
9383156 (release to rejoin at most 316 s). Three losses do not fit `--time 80` under the rule
`ceil5((est + 13) / 0.85)`, which needs est <= 55. Dry runs (`dryrun-final4-INFLIGHT{,-W2}.txt`): rc 0, no REFUSE.
The same pack on bench_pack.sh.v11 is refused (harness fin4j). Submit lines: `submit-INFLIGHT{,-W2}.txt`.

**Pre-registered rule (readout_inflight_gsm8k.py, INFLIGHT_VERDICT).** Per kill, the in-flight set is the I.w<w>
requests with start < kill_unix < end.
- Valid: at least 32 requests are in flight per kill.
- Errored requests (the loss ended them): counted by error kind and reported, never retried.
- PASS requires all three of:
  - no malformed answer (output_check's BAD rule) among the in-flight answers;
  - CORRECTNESS_VERDICT PASS from gsm_check.py on the case (`--correctness`; K = W);
  - per kill, on the answered in-flight requests: losses minus wins against P1's last pass, for the same questions,
    at most max(3, 5% of n), where n is the number of in-flight requests.
- P1's second-to-last pass against its last on the same questions is printed as the noise reference.
- Proposed amendment, recorded 21:08 PT before any INFLIGHT GSM8K data exists (job 9419977 still loading), pending
  the user: at K=3 the CORRECTNESS_VERDICT is noise. Re-reading VERIFY28B-A with `--k 3` gives R1 PASS (mean +0.58)
  and DS FAIL (L -1.42) on the same data. If the user agrees, INFLIGHT reports CORRECTNESS_VERDICT without judging it,
  and PASS = no BAD answer + the per-kill in-flight losses-minus-wins rule. Until then the rule above stands.
- The launcher prints the INFLIGHT lines per case. The verdict stays PENDING until the CORRECTNESS_VERDICT is given.
- Readout after the job: gsm_check.py.v4q (see VERIFY28B-A) gives the CORRECTNESS_VERDICT on the FT case alone, then
  the in-flight readout takes it unchanged:
  ```
  R=logs/pack-INFLIGHT-9419977; for s in s0 s1; do C=$R/$s/g0/01-online-gsm8k-ft-inflight
    PYTHONPATH=$R/harness/final python3 -B tools/final-cascade/gsm_check.py.v4q check --ft $C \
      --expect-commit 28b978bae3 --k 3 --pins tools/final-cascade/part2-pins-fin4j.sha256 > $C/correctness-v4q.txt
    python3 -B $R/harness/final/readout_inflight_gsm8k.py $C --correctness $C/correctness-v4q.txt \
      --harness $R/harness/final > $C/inflight_readout-v4q.txt; done
  ```

## SMOKE-FIN4S and P1S: P1 with the sharded client (2026-11-28 21:17 PT; built and dry-run, not submitted; rules before data)
W1's P1 shards (9416474 s3-s10) are client-bound at l128. One benchmark process ran at ~100% of a core, with loop lag
p95 108-476 ms and ITL p50 0.01 ms (coalesced chunks). Their l128 numbers carry no claim. This set reruns P1 on
harness fin4s (`README-sharded-client.md`): `client_procs=4` on every std_bench line, so each closed-loop run is 4
benchmark processes merged into one result. Launcher `tools/final-restart/bench_pack.sh.v18`, rules `pack_gen.py.v8`
(preflight v10's client_procs gate), freeze 28b978bae3 (`logs/freeze-final4/install.env`), every line seeded with the
table W1 pinned for its model and mode: r1-none.json, r1-offline.json, r1-online.json, ds-none.json (also used for DS
auto/fence, as W1's RD.EPLB.A2A).

| Pack | Shards (est min) | QOS | --time | Node-h reserved / expected |
|---|---|---|---|---|
| SMOKE-FIN4S | R1.SMOKE.none (21) | short, 4 nodes | 40 | 2.7 / 1.4 |
| P1S-1 | R1.P1S.none.0 (75), R1.P1S.offline.0 (75) | short, 8 | 105 | 14.0 / 10.0 |
| P1S-2 | R1.P1S.online.0 (85), DS.P1S.none.0 (85) | short, 8 | 120 | 16.0 / 11.3 |
| P1S-3 | R1.P1S.none.1 (75), R1.P1S.offline.1 (75) | short, 8 | 105 | 14.0 / 10.0 |
| P1S-4 | R1.P1S.online.1 (85), DS.P1S.none.1 (85) | short, 8 | 120 | 16.0 / 11.3 |
| P1S-A2A | DS.A2A.none (46) | short, 4 | 70 | 4.7 / 3.1 |
| Total P1S | 9 shards | | | 64.7 / 45.7 |

Submit lines: `submit-SMOKE-FIN4S.txt`, `submit-P1S-{1,2,3,4,A2A}.txt`. Dry runs (`dryrun-final4-<pack>.txt`): rc 0, no
REFUSE, harness fin4s with 65 pinned files checked, client_procs gate PASS. Each job pairs a shard of one mode with a
shard of another, so a mode's two shards run in different jobs, on different nodes, at different times.
Order: SMOKE-FIN4S alone first. P1S waits for its result (below). Then in the two short slots: P1S-1 then P1S-3, and
P1S-2 then P1S-4, with P1S-A2A after whichever ends first. That is about 4.5-5 h of wall after the smoke. Putting P1S-3 and
P1S-4 on QOS normal (one 16-node pack, --time 120) would halve that wall time, if the user wants it.

**SMOKE-FIN4S / R1.SMOKE.none (est 21): the harness gate for fin4s, not a product claim.**
- One line: W1's `none-ft` P1 line (p1_lines F1) with `bench_loads=128x8192,4x192`, `waves=128=4,4=3`, `min=11`,
  `client_procs=4`. l128 is 4 waves: W1's wave took 31 s client-bound, and about 21 s at the server's rate, so 60-120 s
  steady. W1 s3's cases were ready in about 7 min.
- Pass, all of these:
  - rc 0;
  - every run (warmup-l128, before.0-l128, warmup-l4, before.0-l4): 4 part files in `bench/parts/`, `part_rcs`
    [0,0,0,0], `merge_error` null, merged `bench/<label>.json` and `.stamps.json` present, `completed` = the prompts;
  - `client_cpu_procs.py` PASS: each benchmark pid p95 < 50% of a core, each heartbeat file's lag p95 < 10 ms;
  - `client_cpu_cases.py` PASS;
  - `shard_verdict.py.v6` VALID.
- Report: l128 output tok/s and ITL p50 (> 0.1 ms means chunks are no longer coalesced) against W1's F1 at l128,
  78.4k tok/s; the CPU p95 and lag p95 per part.
- Lag at K=4 is marginal; this is a note, the limit is not changed. W1's l32 runs had one process with 512 streams, the
  per-process load of K=4 at l128. Their heartbeat lag p95 was 7-56 ms (median 10, n=7) at 32-83% CPU, and 8-10 ms at
  34-36% CPU (before.1-l32, n=3). l4 (64 streams) was 1-6 ms. A smoke FAIL on lag alone, with CPU PASS, therefore goes to
  the user as a choice of K=8 (256 streams per process, which divides every P1 load), not a lower limit.

**Amendment, 22:45 PT, before any P1S, P1S-A2A, MTPR or KVREUSE data (the lead, after the SMOKE-FIN4S gate).**
SMOKE-FIN4S 9420355 completed: every run served all prompts and merged; heartbeat lag p95 4 ms; but each of the 4
benchmark processes had CPU p95 53-56% (> 50%), so the smoke is INVALID(client_cpu) and K=4 is too few. Every line of
P1S-1..4, P1S-A2A, MTPR and KVREUSE now carries `client_procs=8` (~27% per process expected; 8 divides every load).
`client_cpu_cases.py` is removed from these packs' validity: it judges the whole client as one process (154% at K=4, by
construction above 50% with K processes); the per-process `client_cpu_procs.py` (each pid p95 < 50%, heartbeat lag
p95 < 10 ms) is the client-CPU rule, as in the user's spec. Everywhere below, read client_procs=8 for client_procs=4
and drop the client_cpu_cases.py bullets. No other rule changes.

**P1S-1..4 / {R1 none, R1 offline, R1 online, DS none} x 2 shards: healthy P1.**
- W1's `p1_lines` construction for each model and mode: the F cell's main, FT-off and FT lines with every failure token
  dropped, at its own l128 (R1 128x10240 at 5 waves, DS 128x8192 at 4) plus l4 (4x320), one launch per arm, on the same
  nodes. The orders are F0 F1 M0 F1 F0 (shard 0) and F1 F0 M0 F0 F1 (shard 1). min=13 for R1 none and offline, 15 for
  R1 online and DS. The generator asserts each line equals W1's (R1 none and offline, both shards) or VERIFY28B-B1's
  (R1 online and DS none, shard 0) before appending `client_procs=4`, and asserts that no line carries cycles=, losses=,
  kill_after_steps=, node_windows= or a kill env.
- n per mode: 4 F0, 4 F1, 2 M0. Each shard gives one FT-vs-main pair per load on its own nodes, so 2 pairs per mode
  and load.
- Validity, per shard (a FAIL voids that shard; no claim is made from it):
  - shard_verdict.py.v6 VALID, which includes client_cpu_procs (each pid p95 < 50%, heartbeat lag p95 < 10 ms);
  - client_cpu_cases.py PASS (every case's client CPU < 50%);
  - client_cpu_procs.py PASS (the same check, also run as a validity readout).
  A mode with fewer than 2 valid shards is reported as incomplete: no pass or fail.
- Report and pass rules are W1 P1's:
  - per mode and arm: median and min tok/s at l128, TPOT p50/p99 at l128, ITL at l4;
  - median(F1)/median(F0) >= 0.98 at l128, and TPOT p50 F1/F0 <= 1.02;
  - median(F0)/median(M0) >= 0.98;
  - the within-arm spread (max - min over n) is reported as the noise floor.
- Why 2 shards per mode: 1 shard gives 1 M0, so a single FT-vs-main pair. In W1 the spread within an arm at l4, the load
  that was not client-bound, was 0.25-0.72% (n=4-8), well inside the 2% margin. W1's l128 spread (2.7-5.3%) was
  client-bound and says nothing about the true noise. If P1S's l128 spread exceeds 2%, the l128 ratios are reported as
  within noise; no shards are added after the data. For reference, W1's l4 (not client-bound): R1 none F1/F0 tok/s
  9532/9698 = 0.983, TPOT p50 6.31/6.20 = 1.018.

**P1S-A2A / DS.A2A.none (est 46): DS auto vs fence all-to-all.**
- W1 RD.EPLB.A2A segment a's lines (`a2a_lines`: ds-main-none.yaml, l32 5632 x repeats 2, auto-0, fence-1, auto-2;
  the auto arms set neither SYNC_PROTOCOL nor FORCE_CFT) with `client_procs=4`; `a2a_default` = the two auto labels.
  Preflight: the auto arms resolve to env {}, protocol auto, sentinel-capable; arms differ only in the compared variable.
- Validity: sentinel_logged.py (every auto rank logs the selection line and none the disabled line; the fence arm logs
  no selection line), client_cpu_cases.py, client_cpu_procs.py, and shard_verdict.py.v6 VALID.
- Report as W1: per load, delta = (mean of the two auto launches - fence) / fence for median tok/s and TPOT p50/p99.
  The noise floor is the difference between auto-0 and auto-2; claim a difference only if |delta| exceeds it.

## OLH: Figure 5's R1 open-loop timeline with the sharded client (2026-11-28 21:55 PT; built and dry-run, not submitted; rules before data)

Harness fin4o (`tools/final-restart/bench_pack.sh.v19`, `pack_gen.py.v9`, `preflight_pack.py.v11`, `SWAPS-fin4o.txt`,
`part2-pins-fin4o.sha256`) = fin4s + `client_procs=K` on the open-loop load:
- K stamped_bench processes, each a Poisson process at rate / K (`--request-rate rate/K --burstiness 1.0`, seed S*K+i,
  num_prompts / K prompts). Independent Poisson processes at rate / K superpose to one Poisson process at the full rate.
- Every part's arrival schedule starts at the start barrier's release (stamped_bench.py.v4h-ol3o), so the parts' late
  starters do not send a burst.
- The load's first send (kill timing) is the earliest part's first request. The t0 guard's snapshot asks all K parts and
  waits for all of them (SNAPSHOT_WAIT_S); `merge_snapshots` cuts them at the earliest part's time, over the window that
  every part covers. A guard stop sends SIGTERM to every part. The result comes from the merged stamps.
- readout_open_loop_timeline.py.v6 reads the merged stamps (`bench/<load>.stamps.json`) and each part's heartbeat
  (`bench/parts/<load>.part<i>.heartbeat`). Rule 5's heartbeat test runs on every process: a window is excluded if any
  process lags more than 1 s or has a gap over 2 s.
- Preflight v11 allows `open_loop=` with K > 1 when K divides num_prompts=, and refuses K > 1 on a hero shard
  (readout_hero_timeline.py reads one heartbeat).
- Self-test: `sharded_open_loop_selftest.py` (12 checks, fake server and processes).

**OLH / R1.OLH.none.{0,1,2} (est 80, --time 120, normal QOS, 12 nodes, --segment=4 --contiguous).**
- The line: RT-R1-RERUN 9406030's open-loop line verbatim (R1 EPLB none, rate 41.88 req/s, OSL 1024, 164352 prompts,
  cycles=3:crash,5:hang,4:crash,11:crash,12+13+14+15:node, seed r1-none.json, fence pinned, the same spec, which is pinned)
  plus `client_procs=4` and `env:TLLM_EXECUTOR_STAGE_TIMING=1`. It is the same line on 3 shards (n=3 jobs of the same
  seed).
- Why K=4: RT-R1-RERUN's one process ran at a median 57% of a core, 84% at p95, with heartbeat lag p95 50 ms and 645
  requests in flight at the median (1553 at p95). That would fail client_cpu_procs. At K=4 each part runs 10.5 req/s,
  about 10.7k output tok/s, about 160 requests in flight at the median (390 at p95), at an estimated 14% CPU median and
  21% at p95.
- Validity, per shard:
  - shard_verdict.py.v6 VALID: its open-loop branch, with rules 1-5 below unchanged, plus client_cpu_procs;
  - client_cpu_procs.py PASS (each part's CPU p95 < 50%, heartbeat lag p95 < 10 ms), also run as a validity readout.
  A client_cpu FAIL voids the shard.
- Open-loop rules (readout_open_loop_timeline.py, unchanged):
  - job 1: the job's checks;
  - job 2: achieved rate within 3% of the spec;
  - job 3: the load ended on its stop file;
  - job 4: window 0's baseline not overloaded (the t0 guard);
  - window 5: rate within 10% over [-2, +5] min, and every process's heartbeat lag <= 1 s with gaps <= 2 s.
  Rules 6-8 and the re-run rule are as in the readout.
- Report: Figure 5's R1 hang panel uses the valid hang windows over the 3 shards and shows their count (0-3). The crash
  and node windows are reported the same way. The executor's stage timing lines over the node-loss and join phases are
  kept for P2c.
- Risk: the lag limit (p95 < 10 ms) at about 160 to 390 requests in flight per part sits between W1's l4 (64 streams,
  1-6 ms) and l32 (512 streams, 7-56 ms). K=8 (num_prompts divides; about 80 to 195 per part) is the fallback, and the
  choice goes to the user; the limit is not changed.

## MTPR: R1 with the model's real MTP acceptance, sharded client (2026-11-28 21:52 PT; built and dry-run, not submitted; rules before data)

Reruns job 9284484 (`logs/r1-unforced-9284484`, arms M F F M M F, ~15 min per case) on the frozen 28b978bae3 and harness
fin4s (`bench_pack.sh.v18`, `pack_gen.py.v8`, `client_procs=4`). Pack `MTPR`, generator block in `gen_final4.py`, submit
line `submit-MTPR.txt`, dry run `dryrun-final4-MTPR.txt` (rc 0, no REFUSE, every preflight line PASS).

**Pack.** 2 shards of 4 nodes in one 8-node short job (`--segment=4`, `--time=110`, est 78 = setup 10 + 4 x 17;
node-h reserved 14.7, expected 10.4). Per shard, same nodes, arms M F F M (`none-main-0`, `none-ft-1`, `none-ft-2`,
`none-main-3`). R1 EPLB none: `r1-main-none.yaml` and `r1-ft-none.yaml` (they differ only in the static load balancer
and `enable_wide_ep_fault_tolerance`), seed `tactics/r1-none.json`, loads `32x5632,128x10240`, waves `32=11,128=5`,
one launch per case, no failure token. min=17: 9284484's cases ran 11.9-15.2 min from launch to finish.
- `mtp_force=0` is the real acceptance: `task.sh.v4p-fin4s:1837-1838` sets
  `TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS` unless `mtp_force == 0` (default 1, with `accept=1`); that env is its only
  setter in the harness, and neither config sets any forcing (`speculative_config: MTP, max_draft_len 1`). Other P1S
  lines carry no `mtp_force=`, so they force.
- Acceptance length (AL) readout: the merged result's `mean_avg_decoded_tokens_per_iter` in `bench/before.0-l<32|128>.json`
  (the weighted mean over the 4 parts; their min and max are not read). It is the key 9284484's readout used
  (`r1-unforced.sh.v2:614`), and its values there were AL 1.946.
- Not the same as 9284484: the seed table (`tactics/r1-none.json`, not `tactics-f8z15`), the fence all-to-all pinned on
  both arms, the sharded client, 2 shards in place of 1.

**Rule (fixed before data; changing it requires the user).**
- Valid shard: `shard_verdict.py.v6` VALID (`verdicts.txt`) and `client_cpu_procs.py` PASS
  (`validity-client_cpu_procs.txt`; `client_cpu_cases` is also declared and feeds the verdict). A FAIL voids the shard.
  With fewer than 2 valid shards the result is reported as incomplete.
- Report, per load (l32, l128), over the pairs of the valid shards (pair 1 = cases 01 and 02, pair 2 = cases 04 and 03;
  up to 4 pairs): the mean and 95% Student t interval of 100 x (FT - main) / main for the acceptance length and for
  output tok/s; median TPOT is also reported.
- No pass or fail threshold. 9284484's readout stated "reported sanity check, not judged" and had none.
  Reference from 9284484 (n = 3 pairs, forced off): AL -0.033% [-0.168, +0.102] at l32 and +0.008% [-0.051, +0.068] at
  l128; tok/s -2.07% [-3.61, -0.53] and -1.35% [-3.60, +0.90].

**Readout.** `/usr/bin/python3 -B logs/final4/readout_mtpr.py logs/pack-MTPR-<JOB>` (prints `MTPR_PAIR`, `MTPR_PAIRED`,
`MTPR_RESULT`). Checked on 9284484's cases laid out as one shard (`--skip-validity`): AL and tok/s per case equal its
`R1_UNFORCED_ROW` lines.

## KVREUSE: KV block reuse across node loss and rejoin, with the stall watcher (2026-11-28 22:15 PT; built and dry-run, not submitted; rules before data)

**Question.** Does the shipping SHA 28b978bae3 (MLA decode fix not in it, `logs/freeze-final4/MANIFEST.md`) hang with
KV block reuse on, across node losses with external rejoin, under load? If it hangs, capture a fresh trace. HANGPROBE7
(9414045) showed that main hangs with no FT and no failure (MLA decode order race), so a stall here may be that race and
not FT. The rule below classifies a stall from its dumps.

**Harness fin4v** (`tools/final-restart/SWAPS-fin4v.txt`): fin4s (sharded client, `client_cpu_procs`) with
`tools/final-probe/stall_watch.sh.v3j-coredump`, the HANGPROBE watcher, in place of v3f. Launcher `bench_pack.sh.v21`,
rules `pack_gen.py.v10`, preflight `preflight_pack.py.v12`, pins `part2-pins-fin4v.sha256`. These are new files; fin4s's
own files are unchanged. task.sh.v4p-fin4s already runs the watcher's rank 0 detection on std_bench cases
(`dump_ranks=0`, :1747-1753). On the first rank 0 iteration stall (no iteration line for 20 s with active requests), every
node writes `stall-1-<host>-rank<r>.threads.txt`, a py-spy dump (`.txt`), and, for each rank other than 0, a GPU coredump
(`.nvcudmp`) plus cuda-gdb's reading of it (`.kernels.txt`, `.kernel<k>.txt`), all in the case directory. The coredump
ends the rank, so a stall ends the case: FT does not get the chance to remove the hung rank, and that is intended.

**Config.** `logs/final4/configs/r1-ft-online-reuse.yaml`, the existing file. The generator asserts it equals
`r1-ft-online.yaml` except `enable_block_reuse: true`. `free_gpu_memory_fraction` is 0.8, the standard value, not a
tight KV pool.

**Shape.** task.sh.v4p-fin4s takes one node cycle per case, and it must be the last cycle (:1572-1614).
`node_windows=` needs `gsm8k=` (:1595). So the three node losses are three FT launches: case `online-ft-reuse-node<n>`
loses node n (ranks 4n..4n+3), n = 1, 2, 3, and rejoins it externally. Each case is the F cell's R1 online FT node line
(the W1 node line's syntax): l32 with the kill after 200-800 decode steps (`kill_after_steps`), 120 s hold, operator
rejoin (`join=external join_via=operator rejoin_prearm=1`), then l128 x 5 waves after the rejoin. The tactics are seeded
with `r1-online.json`, every line has `client_procs=4`, and every line carries HANGPROBE7's coredump env tokens
(`CUDA_ENABLE_USER_TRIGGERED_COREDUMP=1`, pipe and file in /tmp, no global/shared/local memory).
- `KVREUSE-normal`: 1 shard of 4 nodes runs the three cases in sequence, on the normal QOS, `--segment=4 --contiguous`,
  `--time 165`. Estimate 127 min (W1 9416474 s1's node case ran from go to exit in 37 min, so ~121 min expected).
  Node-hours: 11.0 reserved, 8.5 expected.
- `KVREUSE`: the same three lines on 3 shards of 4 nodes in parallel, on the short QOS, `--time 75`. Three launches
  cannot fit the short QOS's 120 min wall. Estimate 49 min per shard (~47 expected). Node-hours: 15.0 reserved, 9.8
  expected.

**Pre-registered rule (fixed before data; changing it requires the user).** Per loss (case):
- PASS: the launcher's verdicts pass with their existing bounds (the loss's membership generation COMMITTED, the external
  rejoin COMMITTED back at N = 16, the declared loads served to the end, rc 0), and there is no `stall-*.request` in the
  case directory (the watcher stayed silent).
- FAIL (stall): any `stall-*.request`. Keep every dump and core. Classify by reading the dumps:
  - main MLA race: a rank's `.kernels.txt` shows `MlaDecodeTs` spinning while the other ranks wait in all-to-all
    dispatch/sanitize (HANGPROBE7's signature);
  - FT path: the stuck ranks' stacks are in FT code (membership, recovery, rejoin, host exchange, spare slots), with no
    spinning MLA kernel;
  - otherwise: unclassified, reported with the dumps.
  A request whose detection window falls inside a planned failover (kill to commit) or a planned rejoin (release to
  commit), and whose dumps show ranks progressing through recovery and not stuck in a kernel, is a watcher false
  positive: the case is INVALID (not PASS, not FAIL) and is reported as such.
- FAIL (other): a launcher verdict fails without a stall request; reported with its failure line.
- Pack answer: "no hang in k/3 losses with block reuse", or "hang in j/3: <class>".
- Readouts, reported and never part of PASS: `kv_preempted` gives `preempted=<count>` per case, summed over the
  survivors at the loss's restore. A NO_PRESSURE or MISSING verdict still reports the count, and 0 is expected (W1
  audit: recovery frees the interrupted requests' KV cache before the quota shrinks). `client_cpu_procs`: a client-CPU
  INVALID is reported; it does not change the stall answer.

**Risk (read before submitting).** The watcher fires on a 20 s rank 0 iteration gap with active requests
(`stall_watch.sh.v3k-coredump20`: v3j with STALL_DETECT_S 20, set by the lead at 22:40 PT before any KVREUSE data; v3j's
10 s left 3 s of margin). W1 9416474 s1's node loss under l32 paused rank 0 for 7 s (18:07:04 to 18:07:11); FT removed
HANGPROBE5's hung rank 27 s after the hang began, so 20 s still dumps a real hang first. A rejoin under load
is not measured with this watcher. The HANGPROBE runs' failover gaps (up to 62 s) had no active requests, so the watcher
did not fire. A false positive ends the case, and the rule above marks it INVALID.
