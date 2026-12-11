# M3.1 EPLB off, 128 per GPU: set 1 (C/A -1.41%) vs set 2 (+0.25%)
Paths relative to `.wideep-ft-runs/claude/logs/`; J = `opt-3arm-m31-none-g16-<job>`. [M] measured, [I] inferred.
Verdict: no rerun needed. The gap is 0.6-0.9 s of stalls in the first prefill burst of the 128-per-GPU window; they hit
A in set 2 and C in set 1 by chance. Steady decode gives C/A -0.37% in both sets.

(a) Launch/config: not the cause.
- [M] `diff -r` of `configs/`, `serve.py`, `bench_opt_steady_driver.py`, `tactics.json` over all 6 job dirs: identical.
  `.out:2`: MAIN=5a75d47400 AFTER=79dc3673bb in all. Env: `tools/bench_opt_steady_3arm.sbatch:218,248-249,271-272`.
  The launcher is not copied into the job dir and its mtime (Dec 4 01:34) is after jobs 9588645/9588652 started, so
  "same launch lines" rests on identical configs/driver/commits/server logs.
- [M] A vs C design difference, same in both sets: C's yaml has `enable_wide_ep_fault_tolerance: true` and a static
  `load_balancer` (num_slots 128, layer_updates_per_iter 0) (`J/configs/m31-ft-none.yaml:4,30-32`); A's has neither.

(b) Tactics: not the cause.
- [M] Seed `opt2-matrix-9477901/tactics-m31-none.json` is copied per job (sbatch:175); its md5 (33f16afb...) equals
  `J/tactics.json` of all 6 jobs. Every arm (A and C) loads and re-saves it at autotuner warmup and adds no entries.
- [M] Rank 0 logs the same 2 cache misses (fused_moe gemm1/gemm2, [128,3072]) in all 24 A/C cases: C is covered like A.

(c) Other load: not the cause (`bench_opt_steady_driver.py:138-156`).
- [M] Per case: warmup, low load (c64 or c512), then c2048 (4096 prompts = 2 waves). Acceptance is forced
  (TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=1; avg_decoded_tokens_per_iter 1.9961 in every part).
- [M] Rank-0 `[metrics]` in the c2048 window (A: server.rank0.log; C: server.node0.log): 1049 iterations per case, nsr
  median 128 with 94% at 128, kv_cache_util median 0.49 / max 0.64, in all 24 cases. Median host_step ~82.0-82.7 ms,
  p95 ~88 ms. Full-batch decode step (985 iterations, mean ms), set 1 / set 2: A 81.68 / 81.49; C 81.85 / 81.78.
  So A is not faster in set 1 and C is not slower.
- [M] Busy-time split (s, set 1 / set 2): steady decode A 80.5 / 80.3, C 80.7 / 80.6. The first 19 prefill iterations
  (wave-1 burst, 133k tokens): A 8.25 / 8.76, C 8.86 / 8.22. Wave-2 prefill is flat at 8.9-9.0.
- [M] Each case is "fast" (8.1-8.4 s) or "slow" (8.7-9.3 s); slow ones contain one 0.6-1.5 s stall among the first ~30
  iterations (e.g. 9597987/01_A iter 1057, 1287 ms). Fast counts: A set 1 4/4, A set 2 2/8, C set 1 1/4, C set 2 8/8
  (Fisher p=0.06 and 0.02, post hoc).
- [M] Excluding the wave-1 burst, busy-time throughput C/A is -0.38% (set 1) and -0.37% (set 2); with it, -0.96% and +0.21%.
- [I] The stall source is unidentified (only /health polls sit nearby). It is not the other load: C set 2 follows c512
  with 0 stalls, A set 2 follows c512 with 6 of 8.

(d) Per part: [M] the 8 parts of a case agree within ~0.3% (9556681/01_A 5300-5344 tok/s), so the difference is per
  server case, not client noise. (e) Node sets: [M] within one job A and C swap fast/slow (9588645 all fast; 9588652,
  9597987, 9597988 A slow, C fast; 9556681 A fast, C mixed); no node-set pattern.

Which set: both are A vs C on the same all-to-all path with identical configs; neither is biased. Set 2 has 8 pairs vs 4.
Quote the pooled 12 pairs (mean -0.30%) next to the steady-decode figure (-0.37%); window noise is ~+/-0.7%.
Rerun: not the same experiment. For a tighter number use 8192+ prompts (4 waves) or time only the steady window.

Checked by worker r100, 07:50 PT, with `tools/stall_check.py <J>`, which drops the window's first iteration, since
its host_step_time is the idle wait for the first request (13.8 s in 9556681/01_A, device time 2.5 ms). Default time
over fault-tolerant time after the first 30 iterations, minus one: -0.36% and -0.40% in set 1; -0.40%, -0.51%, -0.30%
and -0.30% in set 2. Longest step in the first 30 iterations: 455 to 592 ms in a normal case; 996 to 1480 ms in
9556681/03_C, 9558919/03_C and 04_C, and in 01_A and 04_A of 9588652, 9597987 and 9597988; 680 ms in 9588645/04_A.
Within a job the stall hits one arm in both of its cases, so it may not be chance as claimed above (inferred).
The doc's gap sentence now cites this; the tables keep the measured values.
