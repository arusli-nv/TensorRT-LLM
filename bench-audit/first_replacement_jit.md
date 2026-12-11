# The first MiniMax replacement pays about 3.5 minutes of JIT warmup (Dec 4 05:00 PT, worker r96, read-only)

Question (lead 04:41): why did bd-C's MiniMax-M3.1-Flash offline-EPLB rank crash rejoin after 416.3 s
(opt2-matrix-9588755/m31_offline/summary.json:34) when bd-A's DeepSeek-R1 offline-EPLB rejoins took 199.2 and
210.1 s (opt2-matrix-9588753/r1_offline/summary.json cycles)?

Answer: the first replacement of a MiniMax deployment recompiles its JIT kernels during final executor creation;
later replacements in the same job find them cached. It is not the EPLB mode and not the weight load.

| replacement (rank 4 unless noted) | total s | model s | final executor s | sampling prewarm | attention JIT | general warmup | CUDA graph capture | autotuner |
|---|---|---|---|---|---|---|---|---|
| bd-C 9588755, first, pid 2013440 | 402.7 | 123.2 | 276.9 | 58.1 | 99.8 | 56.8 | 55.9 | 4.8 |
| final matrix 9551782, first, pid 707606 | 350.0 | 71.4 | 276.0 | 57.5 | 98.7 | 55.9 | 57.7 | 4.8 |
| final matrix 9551782, later, pid 765797 | 261.2 | 59.4 | 63.1 | 0.2 | 4.1 | 2.3 | 50.4 | 4.8 |
| bd-A 9588753 R1 offline, first | 185.4 | 112.7 | 72.0 | | | | | |

Sources: the `executor_creation: done, total=...` line in each job's m31_offline or r1_offline/server.node1.log
(9588755:437707, 9551782:437740 and :730839, 9588753:6191) and the
`[warmup][pid=<pid>][rank=4][purpose=final_executor] <step>: done in` lines of the same pid. The five warmup
steps are the top-level ones (the attention and general steps contain their per-shape sub-steps) and sum to
the final executor creation within 2 s.

- The extra time is three JIT steps, about 214 s together: the sampling module (FlashInfer) prewarm, the
  TRT-LLM-Gen FMHA JIT warmup for MiniMax's sparse attention ("Running TRTLLM-Gen FMHA JIT warmup", the first
  attention shape alone takes 99.4 s), and the general warmup. The ~48,000 autotuner lines in the window are
  cache lookups that finish in 4.8 s, so autotuning is not the cost.
- The same 276 s profile in two jobs, and its absence in the later replacement, make it reproducible. Cause,
  verified in code and logs (Dec 4 05:15): FlashInfer keeps its JIT cache per workspace slot `flashinfer/rank-<slot>`,
  and each process takes the first slot it can lock, starting at its MPI rank and stepping by its launcher's world
  size (`tensorrt_llm/llmapi/mpi_session.py:96-112` at 79dc3673bb). A replacement has its own launcher, so it does
  not get the failed rank's warm slot. bd-C's k1 replacement took `rank-52`, against its node's `rank-84` to `87` at
  startup (`m31_offline/server.node1.log:70-76, 388874`); its k4 replacements took `rank-24` to `27`
  (`server.node2.log:388851-388868`), slots the DeepSeek-R1 runs had used. The cache root is shared by all of this
  user's jobs, so which slot is free, and whether it is warm for the model, depends on what else runs.
- DeepSeek-R1 shows the same effect (agent af5510c6; slot lines verified). In bd-A 9588753 the offline replacements
  got their startup slots back, `rank-24` to `27` (`r1_offline/server.node2.log:70-76, 5172-5189`), and spent 72 s
  in final executor creation. The none replacements got `rank-41`, `42`, `43` and `56` instead of `rank-72` to `75`
  (`r1_none/server.node2.log:70-76, 5216-5233`) and spent 161-166 s, with sampling prewarm at 58 s against 0.1 s.
  So the 199-210 s against 301-340 s rejoin gap between those two cells is this confound, not EPLB.
- Lever: a replacement that takes the failed rank's slot, for example one derived from its global rank, would find
  a warm cache. That would cut the first MiniMax rejoin by about 3.5 minutes, from about 400 s to the 200-260 s of
  later replacements, and R1's cold-slot rejoins by about 1.5 minutes. This is off the serving path (degraded serving
  continues), so it shortens time at reduced capacity, not an outage. Until then, rejoin times are not comparable
  across cells.
