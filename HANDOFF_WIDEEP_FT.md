# Wide-EP Fault Tolerance in TensorRT-LLM — Engineering Handoff

**Author:** Andrew Rusli (`arusli@nvidia.com`)  
**Date:** December 11, 2026  
**Scope:** Architecture, design rationale, verified GB200 results, PR merge guide, ruled-out directions, quick-start instructions, and roadmap for engineers continuing Wide-EP Fault Tolerance in TensorRT-LLM.

---

## 1. Executive Summary

Wide Expert Parallelism (Wide-EP) shards large Mixture-of-Experts (MoE) models across dozens of GPUs in a Multi-Node NVLink (MNNVL) domain with data-parallel attention and custom all-to-all kernels. Without fault tolerance, any single crashed or hung worker stalls every peer in the all-to-all, triggers a multi-minute full cluster restart, and drops all in-flight requests.

**Wide-EP Fault Tolerance** (`enable_wide_ep_fault_tolerance: true`) keeps a Wide-EP deployment serving through rank crashes, rank hangs, and whole-node process losses:
- **Failover in seconds (1.6–3.0 s median)** instead of ~4 minutes for a full restart, with **0 failed requests** across 38 injected failures (19,275 live streams continued seamlessly; 283,648 total requests) and **0 / 40,960 failed** on final 4-node GB200 E2E validation (`e015d5f28e`).
- **Zero standby expert weights in GPU HBM while healthy:** spare expert slots reserve only virtual address space (~42 MiB shared scratch tiles) and borrow physical pages from the KV cache on demand via CUDA VMM during failover.
- **Same captured CUDA graphs throughout:** failover and rejoin rewrite small fixed-address tables in place; survivors never recapture graphs (~40 s saved).
- **Off-path replacement startup and clean step-boundary rejoin (<1.5 s pause):** replacements replay recorded startup collectives from rank 0's log off the serving path and rejoin without aborting a step.
- **Low healthy overhead:** **0% to −1.8%** throughput against default TRT-LLM on the same all-to-all path across DeepSeek-R1-0528 (MTP) and MiniMax-M3.1-Flash (DSpark) at DEP16 across all EPLB modes (off, offline, online); **FT off = `main`** (verified with feature-off tests).
- **No accuracy impact:** GSM8K non-inferiority across all 1,319 questions within −0.2 to +0.1 pp (healthy, degraded, and rejoined).

### Verified Headline Numbers (GB200 NVL72, DEP16, ISL=OSL=1024)

| Metric | DeepSeek-R1-0528 (MTP, NVFP4) | MiniMax-M3.1-Flash (DSpark, NVFP4) | Notes |
|---|---|---|---|
| **Healthy cost vs default (same A2A path)** | −0.1% to −1.8% (all EPLB modes, 32 & 128 req/GPU) | +0.5% to −1.4% (all EPLB modes, 32 & 128 req/GPU) | Paired ABBA on same nodes (`n = 6–8`) |
| **Healthy cost vs default out-of-the-box** | 0.0% (128 req/GPU), −1.3% (4 req/GPU) | −1.0% (128 req/GPU), −3.8% (4 req/GPU; BF16 small-decode fast path off) | `n = 4` ABBA pairs |
| **Failover to first streamed token (EPLB off)** | **1.6–3.0 s** median (rank crash / node-process loss) vs ~240 s restart | **1.6–3.0 s** median vs ~240 s restart | `n = 3` medians; hang adds 60 s detection window |
| **Final H 4-node E2E validation (`e015d5f28e`)** | Rank crash: **2.25 s** outage / **1.05 s** rejoin; Node loss: **2.85 s** / **1.32 s**; **0 / 40,960 failed** | — | Full serving E2E |
| **Degraded throughput (25% GPUs lost, 512 conc)** | **>80%** of healthy throughput | **>80%** of healthy throughput | Offline EPLB sweep (1–4 ranks lost) |
| **Rejoin serving pause** | **<1.5 s** (off/offline ~0.3–0.6 s; online ~1.0–1.4 s) | **<1.5 s** | Step boundary, no aborted step |
| **Open-loop 52-min multi-fault (5 faults, 42 req/s)** | **99.8%** requests completed (0.2% retryable error), 0 restarts | — | 3 crashes, 1 hang, 1 node loss |
| **Host RAM (`/dev/shm`) for expert backups** | ~92 GiB/node (off/offline ring); ~366 GiB/node (online EPLB) | Proportional to expert weights | 1/N ring vs full online copies |

---

## 2. Architecture & Design Rationale

### Pillar 1: Coordination Without a Shared Communicator
- **Design:** Every worker rank runs in its own 1-rank MPI world. A separate CPU **authority** process (started by rank 0) owns cluster membership and assigns monotonically increasing **generation** numbers. Host collectives run over **`HostExchange`** (per-rank host RAM segments mapped over MNNVL; senders write rows via GPU copy engines, zero SMs; readers wait only on ranks in the active authority membership).
- **Why not MPI ULFM / NCCL / Gloo?** Open MPI 5 ULFM shrinks a job to survivors but cannot cleanly admit restarted processes, preserve CUDA graphs, or fence late NVLink writes. NCCL/Gloo block on dead peers and require rebuilding communicators on membership changes.
- **8-byte epoch-tagged packets:** Each 8-byte slot pairs a 32-bit epoch with data so readers detect freshness in one read without separate ready flags (stress-tested across **166 billion** polled packets, **94 billion** cross-node: **0 torn packets**).
- **Two-barrier protocol (`PROPOSE → INSTALL → COMMITTED`):** If a second failure arrives during a failover or rejoin, the authority supersedes the in-flight transaction with `gen + 1` and a larger failed set rather than locking or rolling back. Every message carries an `incarnation` ID so stale reports from dead processes are ignored.
- **Wait-for-graph hang detection (60 s window):** A hung rank closes no socket, and healthy peers waiting on it also stop making progress. Rather than per-peer timeouts (which cause cascading evictions), each rank reports its progress counter and which peers its all-to-all kernels wait on (`waited_flags`). The authority evicts a rank *only* if: (1) ≥1 peer waits on it, (2) it waits on nobody (or only ranks in a cycle with it), and (3) its progress counter is flat for 60 s (sized above Python GIL pauses).

### Pillar 2: Frozen CUDA Graphs Over Moving Memory
Every virtual address visible to captured CUDA graphs remains fixed for the process lifetime:
1. **In-place control tables (rewritten while idle):** EPLB slot table (device), `MoeExecutionState.active_rank_mask` (device, 4×64-bit words), and `abort` state (pinned host words, polled only after `kAbortPollCycles` ~100k cycles so healthy steps never touch sysmem).
2. **Unbacked spare expert slots via CUDA VMM:** At startup, each GPU reserves VA ranges for enough spare slots to cover one lost node's experts and maps them to ≤42 MiB of shared scratch tiles. On failover, survivors shrink KV cache (`kv_cache_manager_v2`), map freed physical pages behind needed spare slots (`UnbackedSlotMemory.setBacked`), restore weights from host RAM, and rewrite the slot table.
3. **Ring host-RAM backup vs full online copies:** Online EPLB already holds all experts in host RAM. For off/offline EPLB, each node backs up only the *next* node's experts (`1/N` host RAM, ~92 GiB/node for R1 at 4 nodes) and forwards over NVLink on failover.
4. **Late-write fencing + `incomplete_round`:** On every membership change, survivors remap all-to-all and `HostExchange` buffers onto fresh physical pages at the *same* VAs and export handles only to live peers; old pages stay allocated until evicted processes exit. Instead of paying a system-scope fence on every MoE combine, readers run **one** `fence.sc.sys` + `check_incomplete_rounds()` per forward step (+3.5 µs GPU / +14 µs host), folding any aborted peer's write into the sticky host abort flag checked once after `sampler_event.synchronize()`.
5. **Preemption-path KV recompute (no custom KV rollback):** Measured survivor recompute time is 2.2–4.9 s (DeepSeek-R1) and 3.0–5.6 s (MiniMax-M3.1 msa), reusing TRT-LLM's existing preemption/recompute path with minimal `main` diff.

### Pillar 3: Off-Path Replacement Startup & Step-Boundary Rejoin
- Rank 0 records startup collectives into a log tagged with a hash of the TRT-LLM version and checkpoint fingerprint (all non-hidden top-level JSONs + name, size, first/last 1 MiB of every weight file reported by the HF loader).
- A replacement rank (auto-restarted on the same GPU by `_llmapi_node_supervisor`, or launched via `trtllm-llmapi-launch --rejoin-node`) verifies the fingerprint, loads weights, replays recorded collectives (inheriting its predecessor's KV quota without warmup sizing), and captures its own CUDA graphs completely off the serving path.
- Rejoin runs the same 2-barrier authority protocol at a clean step boundary (no abort), verifies placement digests, remaps communication buffers, and admits the replacement (<1.5 s pause). Survivors release emptied spare slots asynchronously and regrow KV cache at subsequent step boundaries.
- **Accepted MVP scope boundary:** Node 0 / Rank 0 hosts the authority, HTTP frontend, request broadcast, and startup log; covering `(N−1)/N` nodes delivers the bulk of large-cluster availability, while making node 0 restartable is a clean follow-up. CFT (checkpoint/restart) is out of scope.

### Extensibility Contract (Backend-Agnostic Core)
The generic runtime (`membership/`, `RankFailureRecovery`, `HostExchange`, node supervisor, `/fault_tolerance_status`) has no model or MoE backend hardcoding. Adding a new model is typically a single entry in `SUPPORTED_ARCHITECTURES` (`tensorrt_llm/_wide_ep_fault_tolerance.py`). New backends plug in via three narrow contracts:
1. **`BindableCommunication`:** fixed-VA `active_rank_mask`, delayed pinned-host `abort` poll, `incomplete_round` mark/check, late-write fencing on `remap` (VMM remap within NVLink; RDMA rkey revocation + QP teardown across domains), and `waited_flags` reporting.
2. **`MoEStaticCapability.supports_spare_slots`:** tune/size active slots only and allocate spare-slot weights in shared unbacked VMM storage.
3. **Model state rollback hook (for future model families):** step-level rollback on abort for mutable in-place state (Mamba/linear-attention recurrent state, external speculative drafters).

---

## 3. PR Stack & Merge Order (`NVIDIA/TensorRT-LLM`)

All core PRs are `MERGEABLE` and pass L0 CI with **0 failed tests** (verified Dec 10–11, 2026).

### A. Standalone `main` PRs (Merge First)

| PR | Branch (`arusli-nv`) | Head SHA | Status | Notes |
|---|---|---|---|---|
| [#22535](https://github.com/NVIDIA/TensorRT-LLM/pull/22535) | `fix/bench-client-sse-error` | `0a7aede15e` | Approved, L0 **SUCCESS** | Benchmark client counts SSE error events as failures |
| [#22506](https://github.com/NVIDIA/TensorRT-LLM/pull/22506) | `ft/combined-adp-disagg` | `9a7f5e787f` | Approved, `MERGEABLE` (CI running) | Stop attention-DP ranks together; fix recompute cached-token reporting |
| [#22507](https://github.com/NVIDIA/TensorRT-LLM/pull/22507) | `ft/combined-runtime` | `7227d4c34e` | Approved, L0 **SUCCESS** | Guided recompute replay, SSE error streams, frontend drain, VMM unmap |
| [#23830](https://github.com/NVIDIA/TensorRT-LLM/pull/23830) | `fix/mla-order-barrier-race` | `89efc3bfe9` | Draft (CI running, Actions green) | **Standalone bugfix (not FT):** PrimTS FP8 MLA decode softmax order-barrier deadlock fix + GPU regression test + refreshed vendor patch |

### B. Core MVP Stack (`A–H`, targeting `feat/wide-ep-ft-mvp` at `678cdbf0ee`)

*Note: `blossom-ci` shows `UNSTABLE` until `ci: full pre-merge approved` is attached; all L0 test stages ran with 0 failures.*

| Order | PR | Scope | Head SHA | Latest L0 | Remaining Items |
|---|---|---|---|---|---|
| 1 (A) | [#22600](https://github.com/NVIDIA/TensorRT-LLM/pull/22600) | Flag + FT MoE all-to-all (rank mask, abort, incomplete-round) | `102cac8c16` | **10,445 / 0** | Approved; attach `ci: full pre-merge approved`; 2 optional nits |
| 2 (B) | [#22674](https://github.com/NVIDIA/TensorRT-LLM/pull/22674) | Unbacked VMM spare slots + EPLB expert restore | `85c2300fe9` | **166,991 / 0** | Approved; attach label; 2 answered `chienchunhung` threads (fixes pushed) |
| 3 (C) | [#22675](https://github.com/NVIDIA/TensorRT-LLM/pull/22675) | Membership record, authority process, rendezvous store | `505d0c386a` | **754 / 0** | Approved, 0 open threads; attach label |
| 4 (D) | [#22676](https://github.com/NVIDIA/TensorRT-LLM/pull/22676) | `HostExchange` & MNNVL memory over changing membership | `7d8cf8b1c7` | **129 / 0** | Approved, 0 open threads; attach label |
| 5 (E) | [#22729](https://github.com/NVIDIA/TensorRT-LLM/pull/22729) | Independent rank startup, replay log, node supervisor | `72deb6fa2d` | **167,975 / 0** | Draft, approved, 0 open threads; undraft + attach label |
| 6 (F) | [#22730](https://github.com/NVIDIA/TensorRT-LLM/pull/22730) | `RankFailureRecovery`, executor failover & rejoin | `86799584bc` | **168,504 / 0** | Draft; 4 answered `chienchunhung` threads (fixes pushed); attach label |
| 7 (G) | [#22731](https://github.com/NVIDIA/TensorRT-LLM/pull/22731) | Serving across lost ranks, multi-node launch, docs, E2E tests | `6bf6075380` | **168,772 / 0** | Draft, approved; 3 answered `chienchunhung` threads (fixes pushed); attach label |
| 8 (H) | [#23193](https://github.com/NVIDIA/TensorRT-LLM/pull/23193) | MiniMax-M3 + DSpark, stream continuation, faster restore, review merges, FT-off fast path | `e015d5f28e` | **168,870 / 0** + 4-node E2E PASS | Draft; attach label; click DCO "Re-run" (>250-commit cap); decide whether `token_ban.py` + `runner.py` FT-off fixes stay in H or split to `main` |

### C. Consolidated Follow-Up Draft PR (Stacked on H)

- **[#23828](https://github.com/NVIDIA/TensorRT-LLM/pull/23828)** (`wide-ep-ft/follow-ups-all`, head `f6bcd6dfcd`, L0 `#75735` **SUCCESS / 0 failed**, `api-compatible` passing; supersedes closed drafts `#23521`, `#23668`, `#23753`):
  1. **VMM `setBacked` segment batching** (`9a74fe317b`, `486eb1519a`): remaps only segments of newly backed slots (~350 ms failover speedup + failure-rollback test).
  2. **Fast rejoin gather** (`f94c6ce7b6`, `c7424aee05`): admits replacements on their first iteration (`212 ms → 2 ms`).
  3. **Replacement read-ahead by load plan** (`e9118052e7`): replacement reads ahead only assigned tensors (`251/215 s → 118/88 s` load; `341/311 s → 206/173 s` total rejoin; draft because it touches shared HF loader).
  4. **Multi-node failover benchmark harness** (`f6bcd6dfcd`, `examples/wide_ep/fault_tolerance/`): parameterized Slurm launcher (`run_slurm_failover.sh`), `matrix`/`openloop` driver (`failover_benchmark.py`), strict SSE streaming client (`stream_client.py`), fault injector (`inject_fault.py`), and reference DEP16 config (`config_deepseek_r1_ft.yaml`).

---

## 4. Quick Start for a New Engineer (Fresh Cluster)

```bash
git clone git@github.com:NVIDIA/TensorRT-LLM.git && cd TensorRT-LLM
git remote add ft-ref git@github.com:arusli-nv/TensorRT-LLM.git
git fetch ft-ref wide-ep-ft/follow-ups-all wide-ep-ft/handoff-archive

# Check out the full stack (H + perf follow-ups + examples/wide_ep/fault_tolerance/)
git checkout -b wide-ep-ft-dev ft-ref/wide-ep-ft/follow-ups-all

# Run the parameterized 4-node GB200 failover benchmark (see examples/wide_ep/fault_tolerance/README.md)
sbatch -N 4 --gpus-per-node=4 --segment=4 --time=01:30:00 \
  --export=ALL,CONTAINER_IMAGE=/path/to/trtllm.sqsh,MODEL_DIR=/path/to/DeepSeek-R1-FP4 \
  examples/wide_ep/fault_tolerance/run_slurm_failover.sh
```

**Cluster prerequisites (GB200/GB300 NVL72):**
- Mount `/dev/nvidia-caps-imex-channels` (MNNVL) and `/dev/gdrdrv` + `ENROOT_ALLOW_DEV=yes` (GDRCopy under R580+ CDMM for online EPLB).
- Pass `--segment=<nodes>` on multi-node Slurm allocations so all nodes share an IMEX domain.
- Ensure Transparent HugePages are `madvise` or `always` and `/dev/shm` is sized for expert backups (~92 GiB/node ring; ~366 GiB/node online EPLB for DeepSeek-R1).
- Set `TRTLLM_NVLINK_ONE_SIDED_A2A_SYNC_PROTOCOL=fence` and `TRTLLM_NVLINK_ONE_SIDED_A2A_FORCE_CFT=0`.

---

## 5. Measured Dead Ends (Do Not Repeat Without New Evidence)

| Area | Hypothesis Tested | Verdict & Takeaway |
|---|---|---|
| **Pageable host pre-warming** | Pre-warming pageable weights avoids per-failover `cudaHostRegister` | **Failed** offline timing gate; keep H's page-locking path. |
| **Offloading `cuMemRelease`** | Releasing dead peers' MNNVL handles on a worker thread hides latency | **No gain:** `cuMemRelease` acquires a global CUDA driver lock and still blocks the main thread. |
| **Post-rejoin slow first step** | Caused by Python GC or a single straggler rank | **Refuted:** 0 GC pauses ≥20 ms; latency splits across ranks in `HOST:forward`. |
| **Per-chunk sync in `_stage_slots`** | Eliminates intermittent repeat-staging slowdown | **Not reproduced** in paired same-rack 8-node runs (0.98× vs 1.00×; rack/driver noise). |
| **NUMA balancing on weight pop** | Automatic NUMA balancing slows replacement loading | **Refuted:** NUMA balancing is already off on GB200 nodes. |
| **KV shrink chunking** | Larger resize chunks speed up `212–572 ms` KV shrink | **Deferred:** `impl.resize` is linear in bytes (`OWN-WORK`); requires C++ instrumentation inside `VirtMem::shrink` / `submitMigrationBatch`. |
| **Rank 0 response flush before `os._exit`** | Delivers event-loop error text to SSE clients | **No-op on `main`:** `_broadcast_event_loop_error` (`base_worker.py:1597-1693`) never enqueues onto `ipc_batched`. Needs upstream `main` change first. |
| **MNNVL unmap floor (~482 ms)** | Software fix for 1 survivor's unmap stall on failover | **Deferred:** intrinsic to current CUDA driver MNNVL unmap synchronization. |

---

## 6. Roadmap

### Phase A — Merge & CI Hardening (1–2 Weeks)
1. Merge the 3 approved `main` PRs (`#22535`, `#22506`, `#22507`) and route standalone MLA fix `#23830` to attention owners.
2. Attach `ci: full pre-merge approved` on `A–H` (`#22600`–`#23193`) to run multi-GPU L0 stages (`l0_gb200_multi_gpus.yml`), resolve remaining review threads, and land `A–H` in order onto `feat/wide-ep-ft-mvp`.
3. Cherry-pick/merge `#23828` (VMM `setBacked` batching, fast rejoin gather, read-ahead I/O, and `examples/wide_ep/fault_tolerance/`).

### Phase B — Performance & Reliability (1–2 Months)
1. **Low-load healthy cost:** Add `active_rank_mask` support to the small-decode BF16-combine fast path (closes the −3.8% gap on MiniMax-M3.1 at 4 req/GPU); capture `check_incomplete_rounds()` inside the decode CUDA graph.
2. **Faster hang detection (60 s → ~5–10 s):** Move worker progress counters off the Python GIL (C++/CUDA-event heartbeat thread).
3. **Faster failover & rejoin:** Overlap VMM backing with host→GPU copies; instrument C++ `VirtMem::shrink` / `submitMigrationBatch`; pre-stage online-EPLB planning before pausing survivors; evaluate optional 1-step KV rollback for very long contexts.
4. **Back-to-back node failures:** Asynchronously rebuild the ring host-RAM backup onto another surviving node while serving degraded.
5. **Faster replacement startup (~3.5–6 min → <60 s):** Stream routed experts from surviving nodes' host-RAM backups over NVLink/C2C instead of rereading shared storage; evaluate NVIDIA Dynamo Snapshot (`ai-dynamo/snapshot`) once multi-node/MNNVL support lands.

### Phase C — Coverage Expansion (2–6 Months)
1. **Additional MoE compute backends:** TRTLLM-Gen (autotune active slots only), DeepGEMM (active-slot workspaces with fixed VAs), MegaMoE (embed mask/abort/fence in fused kernel).
2. **Additional communication backends:** DeepEP, NVSHMEM, NCCL, NIXL EP via the 5-property `BindableCommunication` contract; Lamport triple-buffer reset.
3. **Attention TP > 1:** Failover/rejoin at TP-group granularity + abortable NVLink TP all-reduce.
4. **General speculative decoding & hybrid Mamba/linear-attention:** Step-level `rollback_step(aborted_reqs)` hook for mutable draft KV caches or recurrent state `S`.
5. **Disaggregated serving & Node 0 resilience:** Route KV transfer setup through authority membership; make authority/frontend/startup log restartable (eliminating node 0 SPOF) and support elastic resize.

---

## 7. Key Files & Reference Archive

- **Code (at H `e015d5f28e`):**
  - Config & gate: `tensorrt_llm/_wide_ep_fault_tolerance.py`
  - Membership, authority, startup replay: `tensorrt_llm/_torch/distributed/membership/` (`FAULT_TOLERANCE_DEVELOPER_GUIDE.md`, `authority.py`, `startup.py`, `host_exchange.py`)
  - All-to-all mask, abort, incomplete-round: `tensorrt_llm/_torch/moe/fused_moe/communication/{execution_state.py,nvlink_one_sided.py}`, `cpp/tensorrt_llm/kernels/moe/communication/moeAlltoAllKernels.h`
  - VMM spare slots & expert restore: `cpp/tensorrt_llm/runtime/moeLoadBalancer/unbackedSlotMemory.{h,cpp}`, `tensorrt_llm/_torch/moe/fused_moe/eplb_expert_restore.py`
  - Recovery & recompute: `tensorrt_llm/_torch/pyexecutor/rank_failure_{recovery,model_load,memory}.py`
  - Supervisor & health: `tensorrt_llm/llmapi/_llmapi_node_supervisor.py`, `tensorrt_llm/serve/fault_tolerance_health.py`
  - Feature docs, tests & benchmark: `docs/source/features/wide-ep-fault-tolerance.md`, `tests/integration/defs/test_wide_ep_rank_failure.py`, `examples/wide_ep/fault_tolerance/` (`#23828`)
- **Supplemental Archive (`arusli-nv/TensorRT-LLM`, branch [`wide-ep-ft/handoff-archive`](https://github.com/arusli-nv/TensorRT-LLM/tree/wide-ep-ft/handoff-archive)):** `DESIGN.md`, `DESIGN_DOC.md`, `PRODUCTION_ARCHITECTURE_TRUTH.md`, `evidence/MEASUREMENT_LEDGER.md`, published benchmark CSVs (`design-data/`), architecture SVGs (`arch-diagrams/`), readout scripts (`bench-readouts/`), and patches.
