# Wide-EP Fault Tolerance in TensorRT-LLM — Master Engineering Handoff

**Author:** Andrew Rusli (`arusli@nvidia.com`)  
**Date:** December 11, 2026  
**Scope:** Complete technical handoff, design reasoning, PR stack map, verified benchmark evidence, ruled-out dead ends, and prioritized roadmap for Wide-EP Fault Tolerance in TensorRT-LLM.

---

## 1. Executive Summary

Wide Expert Parallelism (Wide-EP) shards large Mixture-of-Experts (MoE) models across dozens of GPUs in a Multi-Node NVLink (MNNVL) domain with data-parallel attention and custom all-to-all kernels. In default TensorRT-LLM, any single crashed or hung worker stalls every peer in the all-to-all, forces a multi-minute full cluster restart, and drops all in-flight requests.

**Wide-EP Fault Tolerance** (`enable_wide_ep_fault_tolerance: true`) keeps a Wide-EP deployment serving through rank crashes, rank hangs, and whole-node process losses:
- **Failover in seconds (1.6–3.0 s median)** instead of ~4 minutes for a full restart, with **0 failed requests** across 38 injected failures (19,275 live streams continued seamlessly; 283,648 total requests) and **0 / 40,960 failed** on final H 4-node E2E validation (job `9891533`).
- **Zero standby expert weights in GPU HBM while healthy:** spare expert slots reserve only virtual address space (~42 MiB shared scratch tiles) and borrow physical pages from the KV cache on demand via CUDA VMM during failover.
- **Same captured CUDA graphs throughout:** failover and rejoin rewrite small fixed-address tables in place; survivors never recapture graphs (~40 s saved).
- **Off-path replacement startup and clean step-boundary rejoin (<1.5 s pause):** replacements replay recorded startup collectives from rank 0's log off the serving path and rejoin without aborting a step.
- **Low healthy overhead:** **0% to −1.8%** throughput against default TRT-LLM on the same all-to-all path across DeepSeek-R1-0528 (MTP) and MiniMax-M3.1-Flash (DSpark) at DEP16 across all EPLB modes (off, offline, online); **FT off = `main`** (verified with feature-off tests).
- **No accuracy impact:** GSM8K non-inferiority across all 1,319 questions within −0.2 to +0.1 pp (healthy, degraded, and rejoined).

### Verified Headline Numbers (GB200 NVL72, DEP16, ISL=OSL=1024)

| Metric | DeepSeek-R1-0528 (MTP, NVFP4) | MiniMax-M3.1-Flash (DSpark, NVFP4) | Source / Notes |
|---|---|---|---|
| **Healthy cost vs default (same A2A path)** | −0.1% to −1.8% (all EPLB modes, 32 & 128 req/GPU) | +0.5% to −1.4% (all EPLB modes, 32 & 128 req/GPU) | Paired ABBA on same nodes (`n = 6–8`) |
| **Healthy cost vs default out-of-the-box** | 0.0% (128 req/GPU), −1.3% (4 req/GPU) | −1.0% (128 req/GPU), −3.8% (4 req/GPU; small-decode fast path off for BF16 combine) | `n = 4` ABBA pairs |
| **Failover to first streamed token (EPLB off)** | **1.6–3.0 s** median (rank crash / node-process loss) vs ~240 s full restart | **1.6–3.0 s** median vs ~240 s full restart | `n = 3` medians; hang adds 60 s detection window |
| **Final H 4-node E2E smoke (`e015d5f28e`)** | Rank crash: **2.25 s** outage, **1.05 s** rejoin pause; Node loss: **2.85 s** outage, **1.32 s** rejoin pause; **0 / 40,960 failed** | — | Job `9891533` (Dec 10) |
| **Degraded throughput (25% GPUs lost, 512 conc)** | **>80%** of healthy throughput | **>80%** of healthy throughput | Offline EPLB sweep (1–4 ranks lost) |
| **Rejoin serving pause** | **<1.5 s** (off/offline ~0.3–0.6 s; online ~1.0–1.4 s) | **<1.5 s** | Step boundary, no aborted step |
| **Open-loop 52-min multi-fault (5 faults, 42 req/s)** | **99.8%** requests completed (0.2% retryable error), 0 restarts | — | 3 crashes, 1 hang, 1 node loss |
| **Host RAM (`/dev/shm`) for expert backups** | ~92 GiB/node (off/offline ring); ~366 GiB/node (online EPLB) | Proportional to expert weights | 1/N ring vs full online copies |

---

## 2. Architecture & Design Reasoning

The system is built on **three core pillars**, each chosen deliberately over alternatives after probing real GB200 hardware.

### Pillar 1: Coordination Without a Shared Communicator
- **Design:** Every worker rank runs in its own 1-rank MPI world. A separate CPU **authority** process (started by rank 0) owns cluster membership and assigns monotonically increasing **generation** numbers. Host collectives run over **`HostExchange`** (per-rank host RAM segments mapped over MNNVL; senders write rows via GPU copy engines, zero SMs, readers wait only on ranks in the active authority membership).
- **Why not MPI ULFM / NCCL / Gloo?**
  - *Open MPI 5 ULFM:* shrinks a job to survivors, but in our tests could not admit a restarted process cleanly, and does not keep CUDA graphs valid or fence late NVLink writes.
  - *NCCL / Gloo:* block on dead peers and require tearing down and rebuilding communicators on every membership change (mentor-approved decision: `HostExchange` / `MnnvlDist` is final; Mooncake-style process groups are optional future work).
- **Why 8-byte epoch-tagged copy-engine packets without a tear check?**
  - Each 8-byte slot pairs a 32-bit epoch with data so readers detect freshness in one read without separate ready flags. Stress-tested on GB200 across **166 billion** polled packets (**94 billion** cross-node, job `9125469`): **0 torn packets** (while a 4-byte-split control tore `5.1e8` times).
- **Why two authority barriers (`PROPOSE → INSTALL → COMMITTED`) with monotonic generations?**
  - If a second failure happens *during* a failover or rejoin, the authority supersedes the transaction in flight with `gen + 1` and a larger failed set rather than locking or rolling back. Every message carries an `incarnation` ID so stale reports from dead processes are ignored.
- **Why a wait-for graph for hang detection (60 s window) instead of per-peer heartbeats/timeouts?**
  - A hung rank closes no TCP socket, and healthy peers waiting on it also stop making progress. Per-peer timeouts evict innocent stalled peers (cascading evictions).
  - Instead, each rank reports its progress counter and which peers its all-to-all kernels are waiting on (`waited_flags`). The authority evicts a rank *only* if: (1) ≥1 peer waits on it, (2) it waits on nobody (or only ranks in a cycle with it), and (3) its progress counter is flat for 60 s (sized above Python GIL pauses; ranks whose hang detector is explicitly paused, e.g. idle rank 0 waiting for requests, are exempt).
  - *Trade-off:* 60 s hang latency vs zero false-positive evictions. Moving progress counters outside the Python GIL is the clear path to shrinking the window to seconds.

### Pillar 2: Frozen CUDA Graphs Over Moving Memory
- **Design:** Every address visible to captured CUDA graphs stays fixed for the lifetime of the process:
  1. **Control tables rewritten in place while idle:** EPLB slot table (device), `MoeExecutionState.active_rank_mask` (device, 4×64-bit words), and `abort` state (pinned host words, polled only after `kAbortPollCycles` ~100k cycles so healthy steps never touch sysmem).
  2. **Unbacked spare expert slots via CUDA VMM:** At startup, each GPU reserves VA ranges for enough spare slots to cover one lost node's experts and maps them to ≤42 MiB of shared scratch tiles. On failover, survivors shrink their KV cache (`kv_cache_manager_v2`), map the freed physical pages behind the needed spare slots (`UnbackedSlotMemory.setBacked`), restore weights from host RAM, and rewrite the slot table.
  3. **Ring host-RAM backup (EPLB off/offline) vs full host copies (online EPLB):** Online EPLB already holds all experts in host RAM. For off/offline EPLB, each node backs up only the *next* node's experts (`1/N` host RAM, ~92 GiB/node for R1 at 4 nodes) and forwards over NVLink on failover.
  4. **Late-write fencing + `incomplete_round` word:** A hung rank that wakes up still holds old NVLink handles to all-to-all receive buffers. On every membership change, survivors remap the all-to-all and `HostExchange` buffers onto fresh physical pages at the *same* VAs and export handles only to live peers; old pages stay allocated until the evicted process releases them.
- **Why one per-step `check_incomplete_rounds()` + abort check instead of per-layer fences?**
  - A peer that aborts early writes this rank's `incomplete_round` word in the NVLinkOneSided MoE all-to-all workspace (`fence.sc.sys` + CAS) before reusing rows. Rather than paying a system-scope fence on every one of 60+ MoE combine calls, the reader runs **one** `fence.sc.sys` + `check_incomplete_rounds()` at the end of the forward step (cost: +3.5 µs GPU / +14 µs host per step, job `9128970`), folding any incomplete round into the sticky host abort flag checked once after `sampler_event.synchronize()`.
- **Why full preemption-path KV recompute instead of 1-step rollback?**
  - We measured survivor recompute time on both models (DeepSeek-R1: 2.2–4.9 s; MiniMax-M3.1 msa: 3.0–5.6 s — well under the ~10 s bar) with zero custom KV rollback code and zero risk of half-written KV blocks across layers. Reusing TRT-LLM's existing preemption/recompute path keeps `main` diffs minimal; 1-step rollback remains a clean future optimization.
- **Why unbacked spare slots instead of permanent redundant slots (vLLM / SGLang)?**
  - Permanent redundant slots spend GPU HBM every healthy hour. Unbacked VMM slots cost ~0 HBM while healthy and pay only a temporary KV shrink while degraded (and grow KV back after rejoin).
- **Why NOT CFT (Checkpoint/Restart Fault Tolerance)?**
  - Fixed scope decision: fence + live failover path only; CFT is out of scope.

### Pillar 3: Off-Path Replacement Startup & Step-Boundary Rejoin
- **Design:** Rank 0 records every startup collective's result into a startup log tagged with a hash of the TRT-LLM version and model config. A replacement rank (relaunched automatically on the same GPU by its node supervisor, or via `trtllm-llmapi-launch --rejoin-node` after a supervisor/whole-node loss) verifies the hash, loads weights, replays recorded collectives (inheriting its predecessor's KV quota without running warmup sizing), and captures its own CUDA graphs completely off the serving path.
- **Rejoin:** Once ready, the replacement triggers the exact same 2-barrier authority protocol at a clean step boundary (no abort), verifies placement digests across all ranks, maps fresh `HostExchange` and all-to-all buffers, and joins live serving. Survivors release emptied spare slots in the background and regrow KV cache at subsequent step boundaries.
- **Why Node 0 / Rank 0 SPOF is accepted in MVP:**
  - Rank 0 hosts the authority, HTTP frontend, request broadcast, outstanding-request map, and startup log. Covering `(N−1)/N` nodes delivers the bulk of cluster reliability at high scale while keeping the MVP clean; making the frontend + authority restartable is a well-scoped follow-up.

### Extensibility Contract (Backend-Agnostic Core)
The generic runtime (`membership/`, `RankFailureRecovery`, `HostExchange`, node supervisor, `/fault_tolerance_status`) has **zero** model or MoE backend hardcoding. Adding a new model is typically a single allowlist line (`SUPPORTED_ARCHITECTURES` in `tensorrt_llm/_wide_ep_fault_tolerance.py`; Qwen3-235B and MiniMax-M3.1 both ran crash+rejoin with no other FT code).

Any new backend plugs in via three narrow contracts:
1. **Communication (`BindableCommunication`):** (a) read `active_rank_mask` from fixed device pointer, (b) delayed-poll pinned-host `abort` inside every peer wait, (c) mark/check `incomplete_round`, (d) late-write fencing on `remap` (physical VMM remap inside NVLink; RDMA rkey revocation + QP teardown across domains), (e) publish `waited_flags`.
2. **MoE Compute (`MoEStaticCapability.supports_spare_slots`):** tune active slots only, size workspaces by active slots only, allocate spare-slot weights in shared unbacked VMM storage.
3. **Model State (for future model families):** step-level rollback hook on abort for mutable in-place state (Mamba/linear-attention recurrent state, external speculative drafters).

---

## 3. Complete PR Stack & Merge Guide

All core PRs have **0 failed tests on CI** (verified Dec 10–11, 2026).

### A. Standalone `main` PRs (Merge First)

| PR | Branch (`arusli-nv`) | Head SHA | CI State | Action Needed |
|---|---|---|---|---|
| [#22535](https://github.com/NVIDIA/TensorRT-LLM/pull/22535) | — | `0a7aede15e` | **SUCCESS** (L0 72614: 5,962 / 0) | Approved — write-access reviewer merges |
| [#22506](https://github.com/NVIDIA/TensorRT-LLM/pull/22506) | `ft/combined-adp-disagg` | `9a7f5e787f` | **MERGEABLE** (rebased/merged `main` Dec 11, CI running) | Approved — merge once CI finishes |
| [#22507](https://github.com/NVIDIA/TensorRT-LLM/pull/22507) | `ft/combined-runtime` | `7227d4c34e` | **SUCCESS** (L0 75560: 87 stages, 0 failed) | Approved — merge |
| **MLA Race Fix** *(see §3.C)* | `fix/mla-order-barrier-race` | `89efc3bfe9` | Draft PR [#23830](https://github.com/NVIDIA/TensorRT-LLM/pull/23830) on `main` | Standalone PrimTS FP8 MLA decode deadlock fix (unrelated to FT; GPU-proven job `9546628`) |

### B. Core MVP Stack (`A–H`, targeting `feat/wide-ep-ft-mvp` at `678cdbf0ee`)

*"UNSTABLE (0 failed)" means every L0 test passed; multi-GPU stages were skipped only because `ci: full pre-merge approved` is not yet attached.*

| Order | PR | Scope | Head SHA | Latest L0 CI | Review / Action |
|---|---|---|---|---|---|
| 1 (A) | [#22600](https://github.com/NVIDIA/TensorRT-LLM/pull/22600) | Flag + FT MoE all-to-all (rank mask, abort, incomplete-round) | `102cac8c16` | L0 73921: **10,445 / 0** | Approved; add `ci: full pre-merge approved`; 2 optional nits (`pr-threads/22600-brnguyen2.md`) |
| 2 (B) | [#22674](https://github.com/NVIDIA/TensorRT-LLM/pull/22674) | Unbacked VMM spare slots + EPLB expert restore | `85c2300fe9` | L0 75506: **166,991 / 0** | Approved; add label; paste 2 `chienchunhung` replies (`pr-threads/22674-human-{312,560}.md`, fixes pushed) |
| 3 (C) | [#22675](https://github.com/NVIDIA/TensorRT-LLM/pull/22675) | Membership record, authority process, rendezvous store | `505d0c386a` | L0 73958: **754 / 0** | Approved; add label; resolve 8 answered automated threads |
| 4 (D) | [#22676](https://github.com/NVIDIA/TensorRT-LLM/pull/22676) | `HostExchange` & MNNVL memory over changing membership | `7d8cf8b1c7` | L0 73957: **129 / 0** | Approved, 0 open threads; add label |
| 5 (E) | [#22729](https://github.com/NVIDIA/TensorRT-LLM/pull/22729) | Independent rank startup, replay log, node supervisor | `72deb6fa2d` | L0 75503: **167,975 / 0** | Draft, approved; add label |
| 6 (F) | [#22730](https://github.com/NVIDIA/TensorRT-LLM/pull/22730) | `RankFailureRecovery`, executor failover & rejoin | `86799584bc` | L0 75504: **168,504 / 0** | Draft; add label; paste 4 `chienchunhung` replies (`pr-threads/22730-human-*.md`, fixes pushed) |
| 7 (G) | [#22731](https://github.com/NVIDIA/TensorRT-LLM/pull/22731) | Serving across lost ranks, multi-node launch, docs, E2E tests | `6bf6075380` | L0 75564: **168,772 / 0** | Draft, approved; add label; paste 3 `chienchunhung` replies (`pr-threads/22731-human-*.md`, fixes pushed) |
| 8 (H) | [#23193](https://github.com/NVIDIA/TensorRT-LLM/pull/23193) | MiniMax-M3 + DSpark, stream continuation, review merges, FT-off fast path | `e015d5f28e` | L0 75510: **168,870 / 0** + 4-node E2E `9891533` PASS | Draft; add label; click **DCO "Re-run"** (263 commits > 250 app cap; all 263 signed); decide whether to keep `token_ban.py` + `runner.py` FT-off fixes in H or split to `main` |

### C. Follow-Up Consolidation & Standalone PRs (Created Dec 11, 2026)

- **Consolidated Follow-Up Draft PR ([#23828](https://github.com/NVIDIA/TensorRT-LLM/pull/23828), branch `wide-ep-ft/follow-ups-all`, head `f6bcd6dfcd`, targeting `feat/wide-ep-ft-mvp`, stacked on H `e015d5f28e`):**
  Combines all verified performance follow-ups + the cleaned fault-injection harness in **6 atomic, independently cherry-pickable commits** (superseding individual drafts `#23521`, `#23668`, `#23753`, all of which passed L0 with 0 failed tests):
  1. **C++ VMM `setBacked` batching** (`9a74fe317b`, `486eb1519a`, formerly `#23521`, `+327/−155`): remaps only segments of newly backed slots; cuts failover backing time by ~350 ms (GPU-proven `9719174`, `9721497`).
  2. **Fast rejoin gather (`212 ms → 2 ms`)** (`f94c6ce7b6`, `c7424aee05`, formerly `#23668`, `+37/−23`): admits replacements from their first iteration and defers join log (GPU-proven `9819659`).
  3. **Replacement read-ahead by load plan** (`e9118052e7`, formerly `#23753`, `+507/−63`): replacement reads ahead only the tensors it needs; cuts replacement weight load `251/215 s → 118/88 s` and total rejoin `341/311 s → 206/173 s` with 0 failed requests (`9702953`; draft because it touches shared HF loader and missed 2 of 4 strict frozen timing bars: 132 s vs 120 s).
  4. **Parameterized Fault-Injection & Failover Benchmark Harness** (`f6bcd6dfcd`, `examples/wide_ep/fault_tolerance/`): clean, TRT-LLM-standard copy of our multi-node injector (`inject_fault.py`), SSE streaming client (`stream_client.py`), matrix/open-loop driver (`failover_benchmark.py`), parameterized Slurm launcher (`run_slurm_failover.sh`), and reference config (`config_deepseek_r1_ft.yaml`).
- **Standalone `main` Branch (`arusli-nv:fix/mla-order-barrier-race`, head `89efc3bfe9`, on `origin/main` `5d2c44a1e8`):**
  Fixes a real FP8 dual-softmax named-barrier race in `tensorrt_llm/_torch/attention/backends/prims_ts/kernels/mla_decode/throughput_2cta/` (`resources.py`, `tasks.py`, with refreshed `3rdparty/vendor_patches/flashinfer-prims-ts.patch` + `3rdparty/vendor_sources.lock.yaml`) + deterministic GPU regression test (`test_prims_ts_fp8_mla_softmax_order_across_work_tiles`, GPU-proven job `9546628`: bitwise equal, 77.6 µs → 76.6 µs). Ready to open as a `main` PR via GitHub compare or `gh pr create`.

---

## 4. Measured Dead Ends & Ruled-Out Ideas (Do NOT Retry Without New Evidence)

Every item below was probed on GB200 NVL72 with frozen pass/fail specs and explicitly closed so future engineers do not repeat the investigation:

| Item | Hypothesis Tested | Verdict & Proof | Key Takeaway |
|---|---|---|---|
| **`L2-PAGEABLE-WARM`** (`wide-ep-ft/L2-lock`) | Pre-warming pageable host weights at load avoids per-failover `cudaHostRegister` | **CLOSED — FAIL** (`9796819`, Gate 4 fail offline) | Keep H's page-locking path (`PERF2-LOCK` replicates, `9781826`); do not push `L2-lock`. |
| **`L2-DEAD-RELEASE`** | Offloading `cuMemRelease` of dead peers' MNNVL handles to a worker thread removes it from critical path | **CLOSED** (`9814268`) | `cuMemRelease` acquires a global CUDA driver lock even on a worker thread, blocking the main thread anyway. |
| **`POST-RESUME-SLOW`** | Slow first step (~0.2–0.9 s) after rejoin is caused by Python GC or one straggler rank | **CLOSED** (`9831784`) | Slowest pass is `SPLIT` across ranks, always `HOST:forward`; `gc` pauses ruled out (`0` pauses ≥20 ms in rejoin). |
| **`RESTORE-SECOND-SLOW`** | Adding per-chunk `stream.synchronize()` in `_stage_slots` removes intermittent 3.9× slow repeat staging on node 0 | **CLOSED — NOT-REPRODUCED** (`9885716`, same-rack paired 8-node) | Arm `h` `0.98×` (320→314.5 ms) vs arm `s` `1.00×` (305.5→307.0 ms), 0/155,648 failed. Intermittent rack/driver variance; keep `617c2ddb4a` unpushed. |
| **`POP-NUMA`** | Slow replacement weight population is caused by Linux automatic NUMA balancing | **CLOSED** | H1–H3 refuted; NUMA balancing is already off on the GB200 nodes. |
| **`PERF1` (`rank8_dip`)** | 3–7% throughput dip on rank 8 | **CLOSED** | Within run-to-run noise (bin SD 19–25k tok/s, `n = 2`). |
| **`PERF2` (`online_copy_2p3s`)** | One slow node during online EPLB copy (2.3 s vs 0.8–1.1 s) is reproducible | **CLOSED** (`9772235`) | Slow node did not replicate under controlled probe. |
| **`KV-SHRINK` chunking** | Larger resize chunks speed up KV cache shrink (`212–572 ms`) | **CLOSED-DEFERRED** (`9804152`, `9814349`) | `impl.resize` time is linear in bytes (`OWN-WORK`, 0.0–0.1 ms device sync); needs C++ instrumentation inside `VirtMem::shrink` / `finishShrink` / `submitMigrationBatch`. |
| **`AREA4-1`** (`bb86aae420`) | Flushing rank 0's response thread before `os._exit` delivers event-loop error text to streaming clients | **CLOSED — NO-OP on `main`** (`9716475`) | `main`'s `_broadcast_event_loop_error` (`base_worker.py:1597-1693`) never enqueues onto `ipc_batched` queues. Fixing requires upstream `main` change: send `ErrorResponse` via `handle_for_ipc_batched` first, then drain. |
| **`EXIT-CONNECT`** | `test_exit_skips_connect_in_flight` timeout on CI CPU runner | **CLOSED — NOT REPRODUCED** (`9829919`: 30/30 pass; H L0 `75510`: 8/8 CPU stages pass) | Diagnostic patch preserved at `patches/exit-connect-diag.patch` if it ever recurs. |
| **MNNVL unmap floor** | Eliminating 1 survivor's ~482 ms MNNVL unmap on failover | **DEFERRED (driver/VMM floor)** (`9804152`) | Intrinsic to MNNVL unmap synchronization on current driver. |

---

## 5. Prioritized Roadmap & Next Steps

### Phase A — Immediate Merge & CI Hardening (1–2 Weeks)
1. **Merge the 3 `main` PRs** (`#22535`, `#22506`, `#22507` — all green and approved) and **review/merge `fix/mla-order-barrier-race`**.
2. **Attach `ci: full pre-merge approved`** on `A–H` (+ `api-compatible` on the consolidated Follow-Up PR), click **DCO "Re-run"** on H and the Follow-Up PR, and run multi-GPU L0 stages (`l0_gb200_multi_gpus.yml`).
3. **Post the ready replies** to `chienchunhung` (B, F, G) and `brnguyen2` (A) from `pr-threads/`, resolve the 8 answered automated threads on C, and decide whether to keep H's two shared FT-off fixes (`token_ban.py` `min_tokens` across recompute; `runner.py` thinking-budget reset) in the stack or split to `main`.
4. **Land the Follow-Up PR pieces** (`C3` VMM batching + `join-in-loop` first as clean FT wins; review `rejoin-io`'s HF loader changes and `examples/wide_ep/fault_tolerance/` harness separately if preferred).

### Phase B — Performance & Reliability Improvements (1–2 Months)
1. **Low-load healthy cost (BF16 combine fast path):** Add `active_rank_mask` support to the small-decode fast all-to-all mode (currently disabled under FT, causing the −3.8% gap on MiniMax-M3.1 at 4 req/GPU). Also consider capturing `check_incomplete_rounds()` inside the decode CUDA graph (saves ~14 µs host/step) and investigating the remaining −0.54% steady-step cost in `moe_kernels.cu` (`L2-HEALTHY-COST`).
2. **Faster hang detection (60 s → ~5–10 s):** Move worker progress counters off the Python GIL (e.g., C++/CUDA-event heartbeat thread) so the wait-for graph timeout doesn't need to outlast Python GIL stalls.
3. **Faster failover & rejoin:**
   - Overlap VMM spare-slot backing with host→GPU weight copies (careful with device-wide syncs and graph VA safety).
   - Instrument C++ `VirtMem::shrink` / `submitMigrationBatch` to cut the 200–570 ms KV shrink.
   - Pre-stage online-EPLB placement planning before pausing survivors at rejoin.
   - Optional 1-step KV cursor rollback instead of full preemption recompute (only valuable at very long context lengths where recompute exceeds ~10 s).
4. **Back-to-back node failures (ring backup rebuild):** While serving degraded after a node loss (EPLB off/offline), asynchronously copy the lost node's ring backup onto another surviving node so a second failure on the adjacent node remains recoverable.
5. **Faster replacement startup (~3.5–6 min → <60 s):**
   - Root-cause why FT replacement weight population takes ~80 s vs ~30 s default even on warm page cache.
   - Stream routed experts from surviving nodes' host-RAM backups and dense/attention weights over NVLink/C2C instead of rereading from shared storage.
   - Evaluate **NVIDIA Dynamo Snapshot** (`ai-dynamo/snapshot`, CRIU + `cuda-checkpoint` + `CuInterpose`) once it adds multi-node / MNNVL support (today v0.3.0 is single-node only, restoring 8-GPU TRT-LLM GLM-5.3 in ~34 s).

### Phase C — Coverage Expansion (2–6 Months)
1. **Additional MoE Compute Backends:**
   - **TRTLLM-Gen:** autotune active slots only (currently profiles unbacked spare VAs).
   - **DeepGEMM:** size workspaces from active slots only with graph-stable base pointers.
   - **MegaMoE:** fuses dispatch + GEMM + combine into one persistent kernel → embed `active_rank_mask`, delayed `abort` poll, and fence inside the fused kernel.
2. **Additional MoE Communication Backends:**
   - **DeepEP, NVSHMEM, NCCL, NIXL EP:** implement the 5-property `BindableCommunication` contract (pointer mask, delayed abort, incomplete-round, wait evidence, and fencing — physical VMM remap inside NVLink or RDMA memory-key revocation + QP teardown across domains).
   - **Lamport-synchronized buffers:** add local unblock + triple-buffer reset on failover.
3. **Attention Tensor Parallelism (TP > 1):**
   - A lost GPU invalidates its entire TP group's attention shards → failover/rejoin at TP-group granularity + abortable NVLink TP all-reduce with TP-group mask.
4. **General Speculative Decoding (Eagle, standalone drafters):**
   - MTP & DSpark work today because they share append-only KV state. General drafters mutate separate draft KV caches/trees mid-step → add a `rollback_step(aborted_reqs)` hook invoked from `RankFailureRecovery.accept_step`.
5. **Hybrid Linear-Attention / Mamba Models:**
   - Fixed-size recurrent state `S` is overwritten in place mid-step → requires either double-buffered shadow state (instant rollback, 2× recurrent HBM) or periodic host-RAM checkpoints + replay ≤ K tokens, and pinning recurrent state outside shrinkable KV pages.
6. **Disaggregated Serving:**
   - Route KV transfer setup through the authority membership, keep NIXL/UCX descriptors valid across KV shrink/grow, and retarget to replacements after rejoin.
7. **Eliminating Node 0 / Rank 0 SPOF & Elastic Resize:**
   - Make the authority + frontend + startup log stateless/restartable (e.g., replicated metadata or external K8s/Dynamo coordinator) so node 0 can also fail.
   - Support dynamic scale-down/scale-up on demand (currently fixed world size `N` with failover to `N−K` and rejoin back to `N`).

---

## 6. Quick Reference

### Key Files & Symbols (at H `e015d5f28e`)
- **Config & architecture gate:** `tensorrt_llm/_wide_ep_fault_tolerance.py` (`SUPPORTED_ARCHITECTURES`, startup validation)
- **Membership, authority & startup replay:** `tensorrt_llm/_torch/distributed/membership/` (`FAULT_TOLERANCE_DEVELOPER_GUIDE.md`, `authority.py`, `startup.py`, `host_exchange.py`)
- **All-to-all mask, abort & incomplete-round:** `tensorrt_llm/_torch/moe/fused_moe/communication/{execution_state.py,nvlink_one_sided.py}`, `cpp/tensorrt_llm/kernels/moe/communication/moeAlltoAllKernels.h`
- **VMM spare slots & expert restore:** `cpp/tensorrt_llm/runtime/moeLoadBalancer/unbackedSlotMemory.{h,cpp}`, `tensorrt_llm/_torch/moe/fused_moe/eplb_expert_restore.py`
- **Executor recovery & recompute:** `tensorrt_llm/_torch/pyexecutor/rank_failure_{recovery,model_load,memory}.py`
- **Node supervisor & serving health:** `tensorrt_llm/llmapi/_llmapi_node_supervisor.py`, `tensorrt_llm/serve/fault_tolerance_health.py`
- **Docs & tests:** `docs/source/features/wide-ep-fault-tolerance.md`, `tests/integration/defs/test_wide_ep_rank_failure.py`, `examples/wide_ep/fault_tolerance/` (in Follow-Up PR)

### Off-Cluster Survival Map
- **GitHub PRs (`NVIDIA/TensorRT-LLM`):** `#22535`, `#22506`, `#22507`, `A–H` (`#22600`–`#23193`), Follow-Up Draft PR `#23828` (`wide-ep-ft/follow-ups-all`, `f6bcd6dfcd`), MLA Fix Draft PR [#23830](https://github.com/NVIDIA/TensorRT-LLM/pull/23830) (`89efc3bfe9`).
- **GitHub Fork Archive (`arusli-nv/TensorRT-LLM`, branch `wide-ep-ft/handoff-archive`):** this document, `DESIGN.md`, `DESIGN_DOC.md`, `TRANSFER_CONTEXT.md`, full checklists, human reply drafts (`pr-threads/`), raw benchmark CSVs (`evidence/`, `bench-audit/`), patches, figure/slide generators, and custom skills.
- **Portable Bundle (`~/wideep_ft_transfer_2026-12-11.tar.gz`):** everything above plus binary deliverables (`DESIGN_DOC.docx`, `deck.pptx`, `deck_prod.pptx`, `summary_slide.pptx`, `next_steps_slide.pptx`).
