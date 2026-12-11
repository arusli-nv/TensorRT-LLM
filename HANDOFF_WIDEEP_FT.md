# Wide-EP Fault Tolerance in TensorRT-LLM — Internship Summary & Technical Handoff

**Author:** Andrew Rusli (`arusli@nvidia.com`)  
**Date:** December 11, 2026  
**Deliverables:** 13 open PRs on `NVIDIA/TensorRT-LLM` (all `MERGEABLE`), design document (`DESIGN_DOC.docx`), presentation decks (`deck_prod.pptx`), Invention Disclosure (Anaqua ISF `26-SC-4545` / `82022068`).

---

## 1. Important Pull Requests (`NVIDIA/TensorRT-LLM`)

All production code, tests, docs, and the multi-node failover benchmark harness live permanently on `NVIDIA/TensorRT-LLM` PRs (no dependency on local cluster directories or fork branches surviving).

### A. Standalone `main` PRs — Merge First

| PR | Scope | CI / Review Status | Action |
|---|---|---|---|
| [#22535](https://github.com/NVIDIA/TensorRT-LLM/pull/22535) | Benchmark client counts SSE error events as failed requests | Approved, L0 **SUCCESS** (5,962 / 0) | Ready to merge |
| [#22506](https://github.com/NVIDIA/TensorRT-LLM/pull/22506) | Stop attention-DP ranks together at shutdown; report original cached tokens across recompute | Approved, `MERGEABLE` (`9a7f5e787f`, CI running) | Merge once CI finishes |
| [#22507](https://github.com/NVIDIA/TensorRT-LLM/pull/22507) | Runtime/serving fixes: guided recompute replay, SSE stream errors, frontend drain, VMM unmap | Approved, L0 **SUCCESS** (87 stages, 0 failed) | Ready to merge |
| [#23830](https://github.com/NVIDIA/TensorRT-LLM/pull/23830) *(Draft)* | **Standalone bugfix (not FT):** fixes FP8 dual-softmax named-barrier deadlock in PrimTS MLA decode + deterministic GPU regression test + refreshed vendor patch | GitHub Actions green; L0 #75740 passed **159,978** tests (all MLA/GB200 green; 1 unrelated A100 disagg flake `test_llm_disagg_gen_cancelled`) | Undraft, re-run `/bot run`, route to attention/PrimTS owners |

### B. Core Wide-EP Fault Tolerance Stack (`A–H` → `feat/wide-ep-ft-mvp`)

*All 8 PRs are `MERGEABLE`, all review comments are answered, and all 8 passed L0 with **0 failed tests** (`blossom-ci` shows `UNSTABLE` only until `ci: full pre-merge approved` is attached to run multi-GPU stages).*

| Order | PR | Scope | Latest L0 | Status / Next Step |
|---|---|---|---|---|
| 1 (A) | [#22600](https://github.com/NVIDIA/TensorRT-LLM/pull/22600) | `enable_wide_ep_fault_tolerance` flag + FT MoE all-to-all (rank mask, abort, incomplete round) | 10,445 / 0 | Approved, all review threads replied; attach `ci: full pre-merge approved` |
| 2 (B) | [#22674](https://github.com/NVIDIA/TensorRT-LLM/pull/22674) | Unbacked CUDA VMM spare expert slots + EPLB expert restore | 166,991 / 0 | Approved, 2 review fixes pushed & replied; attach label |
| 3 (C) | [#22675](https://github.com/NVIDIA/TensorRT-LLM/pull/22675) | Membership record, separate authority process, rendezvous store | 754 / 0 | Approved, 0 open threads; attach label |
| 4 (D) | [#22676](https://github.com/NVIDIA/TensorRT-LLM/pull/22676) | `HostExchange` & MNNVL memory over changing membership | 129 / 0 | Approved, 0 open threads; attach label |
| 5 (E) | [#22729](https://github.com/NVIDIA/TensorRT-LLM/pull/22729) | Independent rank startup, replay log, node supervisor | 167,975 / 0 | Draft, approved, 0 open threads; undraft + attach label |
| 6 (F) | [#22730](https://github.com/NVIDIA/TensorRT-LLM/pull/22730) | `RankFailureRecovery`, executor failover, recompute, and rejoin | 168,504 / 0 | Draft, all 4 review fixes pushed & replied; reviewer approves + attach label |
| 7 (G) | [#22731](https://github.com/NVIDIA/TensorRT-LLM/pull/22731) | Serving across lost ranks, multi-node launch, feature docs, E2E tests | 168,772 / 0 | Draft, approved, all 3 review fixes pushed & replied; attach label |
| 8 (H) | [#23193](https://github.com/NVIDIA/TensorRT-LLM/pull/23193) | MiniMax-M3 + DSpark support, streamed-request resume, faster restore, review merges, FT-off fast path | 168,870 / 0 + 4-node E2E PASS | Draft; attach label; click DCO "Re-run" (>250-commit cap); decide if `token_ban.py` + `runner.py` FT-off fixes stay in H or split to `main` |

### C. Consolidated Follow-Up PR (Reference / Cherry-Pick Stack on H)

| PR | Scope | Latest L0 | Notes |
|---|---|---|---|
| [#23828](https://github.com/NVIDIA/TensorRT-LLM/pull/23828) *(Draft)* | Stacked on H (`e015d5f28e`): (1) C++ VMM `setBacked` segment batching (−350 ms failover), (2) fast rejoin gather (`212→2 ms`), (3) replacement read-ahead by load plan (`251→118 s` load), (4) parameterized multi-node failover benchmark harness under `examples/wide_ep/fault_tolerance/` | L0 #75735 **SUCCESS / 0 failed**, `api-compatible` PASS | Not meant to merge wholesale — cherry-pick individual commits after H lands (supersedes closed `#23521`, `#23668`, `#23753`) |

---

## 2. Internship Summary & Verified Results

Wide Expert Parallelism (Wide-EP) shards large MoE models across dozens of GPUs in an MNNVL domain with data-parallel attention and custom all-to-all kernels. In default TensorRT-LLM, a single crashed or hung worker stalls every peer in the all-to-all, drops all active requests, and forces a ~4-minute full cluster restart.

**What was built (`enable_wide_ep_fault_tolerance: true`):**
- **Sub-3-second failover with zero dropped requests:** **1.6–3.0 s** median outage on rank crash or node-process loss (vs ~240 s restart), **0 failed requests** across 38 injected failures (19,275 live streams continued seamlessly; 283,648 total requests), and **0 / 40,960 failed** on final H 4-node GB200 E2E validation (`e015d5f28e`).
- **Zero standby expert weights in HBM while healthy:** spare slots reserve only virtual address space (~42 MiB shared scratch tiles) and borrow physical pages from KV cache on demand via CUDA VMM during failover.
- **Same captured CUDA graphs throughout:** failover and rejoin rewrite fixed-address tables in place; survivors never recapture graphs (~40 s saved).
- **Off-path replacement startup + <1.5 s rejoin pause:** replacements replay startup collectives from rank 0's log off the serving path and rejoin cleanly at a step boundary.
- **Negligible healthy cost & zero accuracy impact:** **0% to −1.8%** vs default TRT-LLM on the same A2A path across DeepSeek-R1-0528 (MTP) and MiniMax-M3.1-Flash (DSpark) across all EPLB modes; GSM8K non-inferiority across all 1,319 questions (−0.2 to +0.1 pp healthy, degraded, and rejoined); **FT off = `main`**.

### Headline Measurements (4× GB200 NVL72, DEP16, ISL=OSL=1024)

| Metric | DeepSeek-R1-0528 (MTP, NVFP4) | MiniMax-M3.1-Flash (DSpark, NVFP4) | Notes |
|---|---|---|---|
| **Healthy cost vs default (same A2A path)** | −0.1% to −1.8% (all EPLB modes, 32 & 128 req/GPU) | +0.5% to −1.4% (all EPLB modes, 32 & 128 req/GPU) | Paired ABBA on same nodes (`n = 6–8`) |
| **Healthy cost vs default out-of-the-box** | 0.0% (128 req/GPU), −1.3% (4 req/GPU) | −1.0% (128 req/GPU), −3.8% (4 req/GPU; BF16 small-decode fast path off) | `n = 4` ABBA pairs |
| **Failover to first streamed token (EPLB off)** | **1.6–3.0 s** median (rank crash / node-process loss) | **1.6–3.0 s** median | Hang adds 60 s detection window |
| **Final H 4-node E2E (`e015d5f28e`)** | Crash: **2.25 s** outage / **1.05 s** rejoin; Node loss: **2.85 s** / **1.32 s**; **0 / 40,960 failed** | — | Full serving E2E |
| **Degraded throughput (25% GPUs lost, 512 conc)** | **>80%** of healthy throughput | **>80%** of healthy throughput | Offline EPLB sweep (1–4 ranks lost) |
| **Rejoin serving pause** | **<1.5 s** (off/offline ~0.3–0.6 s; online ~1.0–1.4 s) | **<1.5 s** | Step boundary, no aborted step |
| **Open-loop 52-min multi-fault (5 faults, 42 req/s)** | **99.8%** completed (0.2% retryable error), 0 restarts | — | 3 crashes, 1 hang, 1 node loss |
| **Host RAM (`/dev/shm`) for expert backups** | ~92 GiB/node (off/offline ring); ~366 GiB/node (online EPLB) | Proportional to expert weights | 1/N ring vs full online copies |

---

## 3. Technical Details (Beyond the Slides & Design Doc)

### Core Mechanisms & Invariants
1. **1-rank MPI worlds + Authority + `HostExchange`:**
   - Every worker runs in its own 1-rank MPI world; a separate CPU **authority** (on node 0) owns cluster membership and monotonic **generation** numbers.
   - `HostExchange` runs host collectives over MNNVL-mapped host RAM via GPU copy engines (0 SMs) using 8-byte epoch-tagged slots (verified: **0 torn packets** across 166B polled / 94B cross-node packets).
   - Two-barrier transactions (`PROPOSE → INSTALL → COMMITTED`) supersede cleanly with `gen + 1` if a second failure hits mid-recovery; every message carries an `incarnation` ID.
   - **Wait-for-graph hang detection (60 s):** evicts a rank only if ≥1 peer waits on its `waited_flags`, it waits on nobody (or only ranks in a cycle), and its progress counter is flat for 60 s (sized above Python GIL stalls; idle ranks waiting for requests pause their detector).
2. **Graph-Preserving Failover & Late-Write Fencing:**
   - Fixed VAs rewritten while idle: EPLB slot table (device), `MoeExecutionState.active_rank_mask` (4×64-bit device words), and pinned-host `abort` (polled only after `kAbortPollCycles` ~100k cycles).
   - Unbacked VMM spare slots (`UnbackedSlotMemory`): shrink `kv_cache_manager_v2` → map freed pages behind needed spare slots → restore weights from host RAM (online EPLB full copies or 1/N ring backup forwarded over NVLink) → update slot table.
   - Late-write fencing: on every membership change, remap all-to-all and `HostExchange` buffers onto fresh physical pages at the *same* VAs and export handles only to live peers; old pages stay allocated until evicted processes exit.
   - Single end-of-step `fence.sc.sys` + `check_incomplete_rounds()` (+3.5 µs GPU / +14 µs host) folds any aborted peer's partial combine into the sticky abort flag checked once after `sampler_event.synchronize()`.
   - Recompute reuses TRT-LLM's existing preemption path (2.2–5.6 s measured on R1 & MiniMax-M3.1) instead of custom 1-step KV rollback.
3. **Hardened Edge Cases Resolved During Review (`A–H`):**
   - **EPLB lock-free snapshot & shutdown (`#22674`):** `current_placement()` checks `check_slots_writable()` before reading `oldRankExpertIds`; `FaultTolerantMoeLoadBalancer.shutdown()` calls `abandon_iterations()` when `iter_id > 0` so an interrupted forward cannot deadlock `MoeLoadBalancer::shutdown()` in `waitCpuStage`.
   - **Recompute fidelity (`#22730`):** `min_tokens` counts from C++ `orig_prompt_len` (not `py_orig_prompt_len`, which `reset_for_recompute` grows); stateful logits processors opt into `RequestStatefulLogitsProcessor.reset_request` before context steps; multi-prompt SSE streams emit a single terminal `[DONE]` from `generator_wrapper`. *(Note: `penalties.py:321-323,409` also reads `py_orig_prompt_len` — worth checking if presence/frequency penalties across recompute matter later.)*
   - **Submit/resubmit race (`#22730`, `#22731`):** `base_worker.py` wraps engine enqueue → backend ID store in `_enqueue_in_progress()` waited on by `outstanding_requests()`, keeping LoRA prep outside the span.
   - **Checkpoint fingerprint & CUDA/NVML ordering (`#22731`):** replacement fingerprint hashes all non-hidden top-level JSONs plus name, size, first 1 MiB, and last 1 MiB of every weight file reported by the built-in HF loader (target + draft model; non-HF loaders refused). Supervisor resolves CUDA GPU UUIDs once in a context-free child process via dedicated pipe, queries NVML by UUID, and rejects `CUDA_VISIBLE_DEVICES`/`CUDA_DEVICE_ORDER` in `env_overrides`.
4. **Extensibility Contract (Backend-Agnostic Core):**
   - Adding a supported model is typically one allowlist entry (`SUPPORTED_ARCHITECTURES` in `tensorrt_llm/_wide_ep_fault_tolerance.py`).
   - New communication backends implement `BindableCommunication` (fixed-VA rank mask, delayed abort poll, incomplete-round, late-write fencing on `remap`, `waited_flags`); new MoE backends implement `MoEStaticCapability.supports_spare_slots` (active-slot autotune/workspaces + unbacked spare weight VAs).
5. **Accepted MVP Scope Boundaries:**
   - Node 0 / Rank 0 SPOF (hosts authority, frontend, startup log); CFT (checkpoint/restart) out of scope; restart on same GPU.

---

## 4. Quick Start for a New Engineer (Fresh Cluster)

Check out `#23828` (H + perf follow-ups + parameterized multi-node benchmark harness):

```bash
git clone git@github.com:NVIDIA/TensorRT-LLM.git && cd TensorRT-LLM
git fetch origin pull/23828/head:wide-ep-ft-dev && git checkout wide-ep-ft-dev

# Run the parameterized 4-node GB200 failover benchmark (see examples/wide_ep/fault_tolerance/README.md)
sbatch -N 4 --gpus-per-node=4 --segment=4 --time=01:30:00 \
  --export=ALL,CONTAINER_IMAGE=/path/to/trtllm.sqsh,MODEL_DIR=/path/to/DeepSeek-R1-FP4 \
  examples/wide_ep/fault_tolerance/run_slurm_failover.sh
```

**Required GB200/NVL72 environment setup:**
- Mount `/dev/nvidia-caps-imex-channels` (MNNVL) and `/dev/gdrdrv` + `ENROOT_ALLOW_DEV=yes` (GDRCopy under R580+ CDMM for online EPLB).
- Pass `--segment=<nodes>` on multi-node Slurm jobs (single IMEX domain), ensure Transparent HugePages are `madvise`/`always`, and size `/dev/shm` for host expert backups (~92 GiB/node ring; ~366 GiB/node online EPLB for R1).
- Set `TRTLLM_NVLINK_ONE_SIDED_A2A_SYNC_PROTOCOL=fence` and `TRTLLM_NVLINK_ONE_SIDED_A2A_FORCE_CFT=0`.
- For MiniMax-M3.1 + DSpark: use built-in model (not MegaMoE), `moe_config.backend: CUTEDSL`, `sparse_attention_config: {algorithm: minimax_m3, implementation: msa}`, `enable_block_reuse: false`, and `max_seq_len > 4096` (so draft KV shares target KV manager).

---

## 5. Measured Dead Ends (Do Not Repeat Without New Evidence)

| Area | Hypothesis Tested | Verdict & Takeaway |
|---|---|---|
| **Pageable host pre-warming** | Avoid per-failover `cudaHostRegister` by pre-warming pageable weights | **Failed** offline timing gate; keep H's page-locking path. |
| **Backgrounding `cuMemRelease`** | Offload dead-peer MNNVL handle release to a worker thread | **No gain:** `cuMemRelease` takes a global CUDA driver lock and still blocks main thread. |
| **Post-rejoin slow first step** | Python GC or single straggler rank causes 0.2–0.9 s slow first step | **Refuted:** 0 GC pauses ≥20 ms; latency splits across ranks in `HOST:forward`. |
| **Per-chunk sync in `_stage_slots`** | Fixes intermittent slow repeat staging on node 0 | **Not reproduced** in paired same-rack 8-node runs (0.98× vs 1.00×; rack/driver noise). |
| **NUMA balancing on weight load** | Linux automatic NUMA balancing slows replacement weight population | **Refuted:** NUMA balancing is already off on GB200 nodes. |
| **KV shrink chunking** | Larger resize chunks speed up `212–572 ms` KV shrink | **Deferred:** `impl.resize` is linear in bytes (`OWN-WORK`); needs C++ profiling inside `VirtMem::shrink` / `submitMigrationBatch`. |
| **Rank 0 response flush before `os._exit`** | Delivers event-loop error text to SSE clients | **No-op on `main`:** `_broadcast_event_loop_error` (`base_worker.py:1597-1693`) never enqueues onto `ipc_batched`. Needs upstream `main` change first. |
| **MNNVL unmap floor (~482 ms)** | Software fix for 1 survivor's unmap stall on failover | **Deferred:** intrinsic to current CUDA driver MNNVL unmap sync. |

---

## 6. Prioritized Next Steps

### Phase A — Merge & CI Hardening (1–2 Weeks)
1. Merge the 3 approved `main` PRs (`#22535`, `#22506`, `#22507`); route standalone MLA fix `#23830` to attention owners.
2. Attach `ci: full pre-merge approved` on `A–H` (`#22600`–`#23193`) to run multi-GPU L0 stages (`l0_gb200_multi_gpus.yml`), click DCO "Re-run" on H (`#23193`) and `#23828`, and merge `A–H` in order onto `feat/wide-ep-ft-mvp`.
3. Cherry-pick desired pieces from `#23828` (VMM `setBacked` batching, fast rejoin gather, read-ahead I/O, and `examples/wide_ep/fault_tolerance/`).

### Phase B — Performance & Reliability (1–2 Months)
1. **Low-load healthy cost:** Add `active_rank_mask` support to the small-decode BF16-combine fast path (closes the −3.8% gap on MiniMax-M3.1 at 4 req/GPU); capture `check_incomplete_rounds()` in the decode CUDA graph.
2. **Faster hang detection (60 s → ~5–10 s):** Move worker progress counters off the Python GIL (C++/CUDA-event heartbeat thread).
3. **Faster failover & rejoin:** Overlap VMM backing with host→GPU copies; instrument C++ `VirtMem::shrink` / `submitMigrationBatch`; pre-stage online-EPLB planning before pausing survivors; optional 1-step KV rollback for very long contexts.
4. **Back-to-back node failures:** Asynchronously rebuild the ring host-RAM backup onto another surviving node while serving degraded.
5. **Faster replacement startup (~3.5–6 min → <60 s):** Stream routed experts from surviving nodes' host-RAM backups over NVLink/C2C instead of rereading shared storage; evaluate NVIDIA Dynamo Snapshot (`ai-dynamo/snapshot`) once multi-node/MNNVL support lands.

### Phase C — Coverage Expansion (2–6 Months)
1. **Additional MoE compute backends:** TRTLLM-Gen (active-slot autotune), DeepGEMM (active-slot workspaces, fixed VAs), MegaMoE (embed mask/abort/fence in fused kernel).
2. **Additional communication backends:** DeepEP, NVSHMEM, NCCL, NIXL EP via `BindableCommunication` (RDMA rkey revocation + QP teardown across domains); Lamport triple-buffer reset.
3. **Attention TP > 1:** Failover/rejoin at TP-group granularity + abortable NVLink TP all-reduce.
4. **General speculative decoding & hybrid Mamba/linear-attention:** Step-level `rollback_step(aborted_reqs)` hook for mutable draft KV caches or recurrent state `S`.
5. **Disaggregated serving & Node 0 resilience:** Route KV transfer setup through authority membership; make authority/frontend/startup log restartable (eliminating node 0 SPOF) and support elastic resize.

---

## 7. Key Files Reference (at H `e015d5f28e`)

- **Config & architecture gate:** `tensorrt_llm/_wide_ep_fault_tolerance.py`
- **Membership, authority & startup replay:** `tensorrt_llm/_torch/distributed/membership/` (`FAULT_TOLERANCE_DEVELOPER_GUIDE.md`, `authority.py`, `startup.py`, `host_exchange.py`)
- **All-to-all mask, abort & incomplete-round:** `tensorrt_llm/_torch/moe/fused_moe/communication/{execution_state.py,nvlink_one_sided.py}`, `cpp/tensorrt_llm/kernels/moe/communication/moeAlltoAllKernels.h`
- **VMM spare slots & expert restore:** `cpp/tensorrt_llm/runtime/moeLoadBalancer/unbackedSlotMemory.{h,cpp}`, `tensorrt_llm/_torch/moe/fused_moe/eplb_expert_restore.py`
- **Executor recovery & recompute:** `tensorrt_llm/_torch/pyexecutor/rank_failure_{recovery,model_load,memory}.py`
- **Node supervisor & serving health:** `tensorrt_llm/llmapi/_llmapi_node_supervisor.py`, `tensorrt_llm/serve/fault_tolerance_health.py`
- **Docs, tests & failover benchmark:** `docs/source/features/wide-ep-fault-tolerance.md`, `tests/integration/defs/test_wide_ep_rank_failure.py`, `examples/wide_ep/fault_tolerance/` (`#23828`)
