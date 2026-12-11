# Wide-EP fault tolerance: production architecture and verified facts

Audited Dec 8, 2026 against `.wideep-ft-runs/claude/DESIGN.md` and primary 2026 docs, papers, and PRs.

## 1. Proven today vs. not proven

The crown jewel is **safe, in-place recovery of a live Wide-EP replica**: abort a wedged MoE step without poisoning CUDA contexts, cut off late writes from evicted peers in hardware, remap physical HBM under frozen CUDA graphs with zero dedicated spare-weight HBM while healthy, and commit one consistent membership and routing epoch.

| Proven today (MVP on GB200 NVL72) | Not proven / out of scope today |
|---|---|
| Process crash, 60 s hang, and Scope A node kill (all processes on a non-0 node die; sockets close) | Real tray power cut / kernel panic (60 s TCP keepalive + unverified Blackwell XID 149 -> 94/95) |
| Aggregated serving on DeepSeek-R1 and MiniMax-M3 at DEP16 (store tested to DEP32; zero DEP64/72 runs) | Disaggregated decode (NIXL KV transfer), KVBM / KV connectors, variable-length MTP, Attention TP > 1 |
| NVLink fence path (`NVLinkOneSided`), Cutlass/CuteDSL, GSM8K non-inferiority PASS, auto-rejoin on same GPU | Node 0 / Rank 0 / Authority loss (hard SPOF today; `(nodes-1)/nodes` node-loss coverage; >28.5 s authority stall kills job) |
| Closed-loop degraded serving on R1: 88.1% tok/s (1 rank lost), 82.0% (4 lost); +9% to +19% decode TPOT | **Open P0 deadlock:** ~90 s after node loss on R1 DEP16, survivors deadlock in `cudaEventSynchronize` (blocks claiming multi-minute N-K stability) |

## 2. Core architecture: safe in-place EP recovery

Every MoE layer in wide expert parallelism runs a synchronous all-to-all across active ranks, so one dead or hung rank stalls all peers and forces a 3 to 10 minute full-instance restart (measured warm restart: 338 to 490 s on DeepSeek-R1, 590 to 703 s on M3).

![Whole system architecture](arch_diagrams/arch01_whole_system.png)

### Abort and hardware late-write cutoff

- *Why:* Kernels that trap on timeout poison the CUDA context and crash every surviving GPU. Worse, a rank evicted for a hang or partition may still hold NVLink fabric handles or RDMA keys; delayed writes from a waking peer silently corrupt survivors' buffers.
- *How:* All-to-all kernels poll an `active_rank_mask` and host-mapped `abort_flag` so survivors exit a stuck step cleanly in milliseconds. Before resuming after any eviction without confirmed process death or GPU reset, survivors cut off late writes in hardware: **implemented on NVLink** via VMM page remapping on both data and host-exchange planes (old physical pages remain as a quarantine sink until the evicted rank exits or resets), and **proposed for cross-rack InfiniBand** via NIC RKey/QP revocation. Rejoin needs no cutoff because no live rank is evicted.
- *Limit:* Polling abort rescues cooperative GPU waits; it cannot recover a surviving GPU whose CUDA context is poisoned by a fatal hardware fabric fault.

![Mid-step kernel abort and hardware late-write cutoff](arch_diagrams/arch06_abort_and_cutoff.png)

### Remap without CUDA graph recapture

- *Why:* CUDA graphs bake raw virtual addresses into the command stream; recapturing graphs on failover takes tens of seconds and gigabytes of HBM. Permanently reserving spare GPU HBM wastes KV capacity during the 99.9% healthy case.
- *How:* Reserve spare expert virtual addresses at startup mapped to one tiny scratch page (zero dedicated expert-weight HBM while healthy) and exclude empty slots from MoE autotuning. On failover, shrink the VMM KV pool to back those fixed virtual addresses in place so survivors replay the exact same captured CUDA graphs.
- *Limits:* Failover trades KV capacity for expert weights, potentially at peak load. The KV-pressure preemption loop is unit-tested only (not yet run on R1), restore-fit already rejected R1 NVFP4 DEP4 (-19.5 GB short), fixed-slot KV v2 regions (sliding window, Mamba) cannot shrink, IMEX async memory release took ~2 s in one retry (295 MB short), and post-failover graphs run tactics tuned for healthy active slot counts and larger per-GPU batch buckets.

![Frozen CUDA graphs over moving VMM memory](arch_diagrams/arch02_vmm_cuda_graphs.png)

### Deterministic expert restore decoupled from storage

- *Why:* Online EPLB continuously migrates and replicates experts during serving, so survivors cannot assume startup placement; any routing mismatch silently corrupts outputs.
- *How:* Survivors gather live slot state, compute a deterministic restore plan, and verify a shared placement digest before writing weights across EPLB off, offline, or online modes. Storage is decoupled into a 3-tier fallthrough: (0) reuse a live peer GPU EPLB replica in place (zero copy) or copy over NVLink, (1) a host-RAM ring (MVP source; production rebuilds the ring in the background to close the node X + X+1 exposure window once rebuilt), and (2) pre-swizzled contiguous local NVMe blobs via GDS/`io_uring` when host RAM is claimed by KVBM (avoiding 10 to 30+ s raw safetensors + Python swizzling).
- *Limit:* A second failure before rejoin only survives if remaining spare slots, KV headroom, and surviving backup copies still cover every lost expert.

![Deterministic expert restore and 3-tier backup](arch_diagrams/arch07_tiered_expert_restore.png)

### Pause, repair, resume, and isolated rejoin

- *Why:* You need two synchronization points so no rank mutates shared NVLink memory while a peer is still finishing the old step (**Pause**), and no rank starts sending tokens under the new routing table before every peer has finished loading its restored experts (**Resume**). Conversely, replacement startup takes seconds with GPU memory caching and minutes from cold storage (108 s warm isolated probe; ~4 min cold Lustre), so blocking survivors during replacement boot would turn rejoin into a multi-minute outage.
- *How:* Failover runs a simple **Pause -> Repair -> Resume** handshake (`PROPOSE -> INSTALL -> COMMITTED` on the wire): (1) wait until every survivor exits the stuck step and reports live slots, (2) shrink KV, remap VMM, restore experts, and verify a matching placement digest, (3) wait until every survivor finishes before resuming at N-K. Replacements boot alone off the serving path and join at a clean step boundary with zero aborted steps.

![Failover and rejoin protocol](arch_diagrams/arch03_failover_rejoin_protocol.png)

- *Sequential today vs. pipelined production (Failover):* Today `INSTALL` runs strictly serially (`Gather+Plan` -> `KV shrink` -> `VMM remap` -> `Back + Copy weights (1 to 2.3 s)` -> `Mask + EPLB`), followed post-commit by 2 to 5 s of full survivor KV recompute while Rank 0 diffs gathered `request_ids` to replay plain lost-rank streams. In production, while hard dependencies stay enforced (abort/drain before memory mutation; back VMM before DMA write; weights loaded before `COMMITTED`), **KV shrink and VMM workspace remap run on parallel streams**, **layer weight DMA pipelines per layer**, and post-commit drops to **1-step logical KV cursor rewind + async Dynamo Request Migration**.

![Failover profiler pipeline: sequential MVP vs pipelined production](arch_diagrams/arch10_failover_pipeline.png)

- *Sequential today vs. pre-staged production (Rejoin & request queue handoff):* Today, after the replacement finishes isolated boot, survivors wait for the entire in-flight step to end (up to 6.5 s on M3 triton monolithic prefill), then freeze synchronously to import handles, update routing, and let **Rank 0 synchronously hand its waiting request queue to the joiner** (`_hand_over_waiting_queue` in one collective round), followed by suspending KV pools on the next step to unback spares. In production, **handle exchange & workspace import pre-stage in background while survivors keep serving** (safe while joiner's `active_rank_mask` bit is 0), chunked prefill bounds the step-boundary wait (< 50 ms) for a sub-100 ms mask/plan flip, an **external Dynamo KV router ramps traffic asynchronously** (eliminating Rank-0 queue handoff), and empty spares unback asynchronously without suspending the batch.

![Rejoin profiler pipeline: sequential MVP vs pre-staged production](arch_diagrams/arch11_rejoin_pipeline.png)

### Failure detection and wait-for-graph attribution

- *Why:* Peer-to-peer detection risks split-brain. On hangs, synchronous MoE barriers stall all healthy peers behind the single stalled rank; external health checks see every rank stalled and local watchdogs kill innocent peers.
- *How:* One authority off the per-token hot path owns epochs and membership transitions; wait-chain tracing isolates the single sink that is waited on, waits on nobody, and makes no progress.
- *Limits:* Blind to **gray stragglers** (a thermally throttled GPU or degraded NVLink lane still makes progress, dragging the whole replica down indefinitely). A fabric fault that creates a wait cycle loses all its members. Above 32 ranks, a kernel lane names only the peer it currently waits on, so two hung ranks 32 apart take two hang timeouts (~120 s). The 60 s timeout protects against long monolithic prefills, on-path grammar compilation, and GIL stalls; dropping it to 5 to 10 s requires chunked prefill, off-path grammar compilation, and non-GIL progress tracking together.

![Wait-for-graph hang attribution](design/figures/fig05_hang_chain.png)

## 3. Real failure timelines, goodput, and the two existential blockers

Client-visible outage is **detection + kill-to-commit + survivor KV recompute**, not kill-to-commit alone. All measured numbers below are DeepSeek-R1 DEP16 (NVLink fence path, 32 req/GPU closed loop; `DESIGN.md` sections 10, 13, 17, 20).

| Failure class | Detection | Kill -> Commit | Post-commit impact (R1 DEP16) | Rejoin pause |
|---|---|---|---|---|
| Process crash (non-0 rank) | ms (TCP close) | 1.65 to 2.93 s (M3: 0.8 to 1.6 s) | +2 to 5 s survivor KV recompute; 88.1% tok/s, **+9% TPOT** (15.05 -> 16.37 ms) | 0.25 to 1.21 s R1 (M3 triton: up to 6.5 s waiting on long prefill) |
| Scope A node kill (all procs die) | ms (TCP close) | **5.58 to 6.88 s** (M3: 2.7 to 4.0 s) | +2 to 5 s recompute; 82.0% tok/s, **+19% TPOT** (15.05 -> 17.84 ms); **open P0 at ~90 s** | Same (manual `--rejoin-node`) |
| Silent tray power cut / panic | **60 s** (`DEAD_TIMEOUT_S`) | ~6 s (untested) | **Unverified:** Blackwell XID 149 -> 94/95 risk may kill surviving NVL72 GPUs | Needs spare node + IMEX swap |
| Hard hang (non-0 rank) | 60 s (`HANG_TIMEOUT_S`) | 62.1 to 63.3 s total | Same as crash; 2 hangs 32 apart at >32 ranks take ~120 s | Same as crash |
| Gray straggler (slow GPU/link) | **Not detected** | Never triggers | Whole replica slows to straggler speed indefinitely | N/A |

Healthy-mode baseline: FT-off SASS is identical to main (-0.06% tok/s, CI -0.92 to +0.80). Healthy FT-on costs -0.53% to -1.65% at 32 req/GPU and -1.37% to -2.53% at 128 req/GPU on R1; the fence-vs-sentinel tax (+5.65 us/call across ~120 calls, ~0.7 ms/step) accounts for most of this overhead on BF16-combine configs (M3).

### Two existential blockers before production claims

1. **Open P0 post-node-loss deadlock (`DESIGN.md:1032`):** ~90 s after a Scope A node loss on DeepSeek-R1 DEP16 (`jobs 9389981, 9403567, 9404297`), every survivor deadlocks in `cudaEventSynchronize` at 100% GPU utilization and 0% memory utilization (with EPLB online and off). The hang detector waits out the **60 s** `HANG_TIMEOUT_S`, evicts a rank (likely innocent, since all survivors spin with no true sink), and restores in under 1 s. The comm-kernel root cause remains open (worth checking correlation with the ~90 s = 60 s keepalive + 30 s cut-off exit / IMEX handle teardown window). Until solved, we cannot claim multi-minute degraded N-K stability.
2. **Unverified GB200 hardware survival (XID 149 -> 94/95):** InfiniBand RDMA isolates a dead peer asynchronously as a NIC completion error. Direct MNNVL load/store maps remote HBM into GPU address space; per NVIDIA's Blackwell XID catalog, remote NVLink link-down events (XID 149) can escalate to XID 94 (`RESTART_APP`) or XID 95 (`RESET_GPU`) on a surviving requester. If a real mid-step tray power cut triggers XID 94/95 on survivors, the entire NVL72 domain dies and the validated envelope narrows to software crashes on healthy GPUs. A physical tray-cut test is mandatory.

## 4. Production gaps and partner contracts

### NVIDIA Dynamo integration contract

Dynamo provides the outer cluster shell (external KV routing, request migration, pod lifecycle, weight caching via GMS/Snapshot) while Wide-EP FT keeps each multi-GPU EP replica alive internally.

![Software crash vs hardware fault domains](arch_diagrams/arch04_dynamo_failure_domains.png)

- **Crossover question (when degraded N-K beats abort + fast same-GPU restart):** On a software crash with a healthy GPU, fast GMS-backed same-GPU restart (seconds, vs. 108 s warm isolated startup today) narrows the case for N-K expert remapping, though our step abort, late-write cutoff, and step-boundary admission remain required so the other 15 to 71 GPUs do not deadlock. Degraded N-K serving is strictly required on **hardware faults** (GPU reset, fatal XID, dead node) where GMS HBM is wiped and Kubernetes takes minutes to provision a spare node, contingent on proving NVL72 survives hardware loss without cascading XID 94/95 and contingent on SLO tolerance for +9% to +19% degraded TPOT.
- **Four explicit contracts Dynamo needs from us:**
  1. **Per-request migration signaling:** Because surviving workers stay alive under FT, Dynamo Frontend Request Migration does not automatically see a stream drop for failed-rank requests. We must expose an explicit per-request error/migratable status (especially for stateful requests like guided decoding or multimodal, which return HTTP 503 today).
  2. **Degraded-capacity health reporting:** Publish active rank count, degraded TPOT, and KV headroom upward so the KV router can shed load or fail over to another replica if degraded goodput violates SLO.
  3. **Disaggregated decode (currently out of scope):** Production wide EP is predominantly disaggregated decode with NIXL KV transfer and MTP; surviving ranks must re-register NIXL KV transceivers across membership epochs and coordinate prefill-to-decode retries.
  4. **KVBM coexistence (currently out of scope):** KV connectors are unsupported under FT today; host-RAM expert rings cannot coexist with KVBM until KV connectors support epoch rollback and expert backup falls through to pre-swizzled NVMe.

### TRT-LLM backend contract

Rather than re-engineering FT per backend, every MoE and all-to-all backend plugs into one narrow contract (compiled out / zero-cost when FT is off):

- **Compute backends (Cutlass, CuteDSL, TRTLLM-Gen, DeepGEMM, MegaMoE):** Accept demand-paged spare VMM slots at fixed virtual addresses and exclude unbacked slots from autotuning.
- **All-to-all backends (sentinel path, DeepEP, NVSHMEM, NIXL-EP, NCCL-EP):** Implement four narrow kernel hooks:
  1. **Dynamic `active_rank_mask` (device pointer):** Skip sending to or waiting on excluded peers; updated in place without recapturing CUDA graphs.
  2. **Delayed host `abort_flag` polling:** Only *after* a peer wait exceeds `kAbortPollCycles` (~100k cycles, so healthy waits pay zero extra sysmem reads), one thread per block polls a pinned host abort flag and returns cleanly instead of calling `__trap()`.
  3. **Wait-evidence write (`waited_flag`):** When a wait drags past `kAbortPollCycles`, publish which `peer_rank` is blocking this rank to host-visible memory for the Authority's wait-for-graph.
  4. **Graph-drain short-circuit (`incomplete_round`) + fixed-VA workspace:** Once one layer aborts, set `incomplete_round` so remaining layers already queued inside the same CUDA graph skip peer waits and drain back to CPU; keep workspace pointers at fixed virtual addresses for hardware late-write cutoff (VMM remap on NVLink, NIC RKey/QP revocation on RDMA).
- Moving FT onto the `NVLinkOneSided` sentinel path is the immediate lever to close the ~+5.65 us/call healthy decode tax.

### Hard engineering seams from MVP to production

![MVP seams to settled production path](arch_diagrams/arch05_seams_mvp_to_prod.png)

- **High-availability (HA) authority (eliminating the Node-0 SPOF):** Today losing Node 0, Rank 0, or stalling the authority >28.5 s kills the deployment. Moving to active-standby HA off the GPU nodes is not just adding a Kubernetes Lease. It requires: (1) a write-ahead epoch log persisted before broadcasting `PROPOSE`/`INSTALL`, (2) monotonic leader term tokens distinct from membership epoch so a paused old leader cannot commit, (3) idempotent roll-forward `INSTALL` (VMM remaps cannot roll back mid-transition), and (4) replicating the rendezvous store that holds `StartupReplay` records (today torch's `TCPStore` client does not reconnect).
- **Step rollback (`O(1)` logical cursor rewind vs. full recovery):** Deferred prefix-cache commit already exists (`DESIGN.md:392`). Extending from full-request KV recompute (2 to 5 s R1) to 1-step append-only KV cursor rewind is `O(1)` only for the logical KV cursor; production must also undo variable-length MTP draft state, block-allocator allocations/frees, partial KVBM offload/onboard copies, and double-buffered Mamba/drafter state.

  ![Step rollback and in-flight requests](arch_diagrams/arch09_step_rollback.png)
- **Multi-rack host collectives (`>72 GPUs`):** `MnnvlDist` cannot cross NVL72 racks and regresses 32-GPU request bursts 3x (62.6 vs. 21.0 ms MPI). Reject flat `O(N^2)` NIXL writes (NIC saturation) and Mooncake PG (10 s timeout + 30 s reconcile, no cut-round agreement). Even with independent per-rank schedulers behind an external router (which removes only the rank-0 *request payload* broadcast), Attention DP still requires a per-step allgather of token counts, graph buckets, and dummy steps with abort and cut-round agreement. A hierarchical tree RDMA transport (NIXL/UCX) must additionally define interior-node loss and tree cut-round recovery.

  ![Host collectives scaling beyond one NVL72](arch_diagrams/arch08_host_collectives_scale.png)
- **Orchestration and remaining model scope:** Add Kubernetes Scope B pods, an NVML/DCGM health gate (quarantine broken GPUs instead of crash-looping), spare-node rejoin (`IMEX_NODE_DISCONNECTED_GRACE_TIME` + CUDA 13.0 logical hostnames + dynamic node subgroups), explicit state transfer for planned scale-up (`StartupReplay` stays for fixed-N recovery), Attention TP > 1 (fail/rejoin per TP group with abortable NVLink all-reduce), beam search, and stateful guided/multimodal recovery.

## 5. Ecosystem comparison (matched by fault class)

Comparing planned elastic resize against crash kill-to-commit or multi-rack RDMA failover misleads; below are the matched mechanical differences across vLLM (`NIXL EP`, Oct–Dec 2026 PR `#69792`), SGLang + Mooncake (`arXiv:2605.10670v1`), and NVIDIA `NCCL-EP` (`arXiv:2603.13606`).

| Capability | vLLM Elastic EP (`NIXL EP`) | SGLang + Mooncake EEP | TensorRT-LLM FT (MVP) |
|---|---|---|---|
| Crash / node failover | Timeout-driven (`nixl_ep` 30 s default / 5 s test + Gloo); `deepep_v2` & `flashinfer` trap and kill survivors | 1 s GPU timeout + Mooncake PG (10 s timeout / 30 s reconcile); 6 to 11 s RDMA failover | ms TCP crash -> 1.65 to 2.93 s R1 crash, **5.58 to 6.88 s R1 node kill** (60 s on silent power cut) |
| Late-write cutoff | RDMA disconnect | Clear active bit + reprogram QP | VMM page remap on NVLink (IB RKey revocation proposed) |
| Expert backup & HBM | Redundant slots, peer transfer, disk | Redundant slots, 167.5 GiB/node RDMA DRAM | Zero dedicated spare-weight HBM while healthy (VMM KV borrow + host-RAM ring) |
| In-flight requests | Lost-rank retry above engine | Fail in-flight, retry above engine | Survivors recompute (2 to 5 s R1); plain streams resume, stateful return 503 |
| Rejoin & elasticity | Planned scale-up (0.82 s) & scale-down (1.96 s) | Planned & fault resize inside `max_group_size` (4 to 15 s) | Fixed-N rejoin only (0.25 to 1.21 s R1; up to 6.5 s M3 triton) |
| Scale & SPOF | Multi-rack NVLink + IBGDA RDMA | Multi-rack NVLink IPC + IBGDA RDMA | Single NVL72, DEP16 measured (DEP32 store), **Node-0 SPOF** |

**Bottom line:** Our genuine differentiators are **frozen CUDA graphs over unbacked VMM spares**, **millisecond host-flag abort without trapping CUDA**, and **NVLink VMM late-write cutoff**. Their genuine leads are **multi-rack RDMA**, **planned elastic resize**, and **no Node-0 SPOF**. `NCCL-EP` (`ncclEpUpdateHandle`) simplifies graph-safe communicator shrink, and `NIXL EP` already supports dynamic NVLink + RDMA membership, making both strong transport candidates once paired with our abort flag, late-write cutoff, and epoch-commit contract.

## 6. Full production delta by owner (Keep / Add / Change / Remove)

Organized from GPU kernels up to cluster orchestration so each subsystem owner sees their exact long-term boundary.

### 1. All-to-All Kernels & Transport *(TRT-LLM Comm / DeepEP / NIXL-EP / NCCL-EP owners)*
- **KEEP:** Compile-time FT-off gate (identical SASS when off); fixed-VA workspace pointers for hardware late-write cutoff.
- **ADD:** The 4 narrow kernel hooks on every production backend (`NVLinkOneSided` sentinel, DeepEP, NVSHMEM, NIXL-EP, NCCL-EP): (1) device-pointer `active_rank_mask`, (2) delayed host `abort_flag` polling past `kAbortPollCycles` returning cleanly without `__trap()`, (3) `waited_flag` wait-evidence write, (4) `incomplete_round` graph-drain short-circuit. Add abortable NVLink all-reduce for Attention TP > 1.
- **CHANGE:** Move FT from `NVLinkOneSided` fence onto **sentinel** (closes the `+5.65 us/call` healthy tax); add **InfiniBand NIC RKey/QP revocation** alongside NVLink VMM page remap for cross-rack late-write cutoff.
- **REMOVE:** Fence-only restriction; trap-on-timeout in the normal FT wait path (keep trap only at `>= 2x HANG_TIMEOUT_S` as a last-resort backstop).

### 2. MoE Compute, Memory & CUDA Graphs *(TRT-LLM MoE / Runtime owners)*
- **KEEP:** Unbacked VMM spare slots at fixed virtual addresses (zero dedicated expert-weight HBM while healthy) + VMM KV-pool shrink/grow so survivors replay the exact same captured CUDA graphs.
- **ADD:** Support for **TRTLLM-Gen, DeepGEMM, MegaMoE** (2 hooks: accept demand-paged spare VMM slots + exclude unbacked slots from autotuning); Attention TP > 1 (fail/rejoin per TP group); restore-headroom accounting for non-shrinkable fixed-slot KV v2 regions (sliding window, Mamba).
- **CHANGE:** Root-cause and close the **open P0 ~90 s post-node-loss deadlock**; handle async IMEX memory-release lag cleanly; validate KV-pressure preemption loop on DeepSeek-R1.
- **REMOVE:** Nothing core; the VMM + frozen-graph mechanism stays intact.

### 3. Expert Weight Backup & EPLB *(EPLB / Storage owners)*
- **KEEP:** Deterministic live-slot gather + shared placement digest across EPLB off, offline, and online modes.
- **ADD:** 3-tier fallthrough: Tier 0 live peer GPU EPLB replica (zero-copy in place or fast NVLink copy) -> Tier 1 **background-rebuilt** host-RAM ring (closes cascading node X + X+1 loss window once rebuilt) -> Tier 2 **pre-swizzled contiguous local NVMe blobs** via GDS/`io_uring` (zero host RAM when KVBM claims host DRAM); vectorized online-EPLB restore planning.
- **CHANGE:** Replace static host-RAM ring with dynamic background ring rebuild + storage-tier fallback.
- **REMOVE:** Static-only ring assumption and manual `/dev/shm` cleanup workarounds.

### 4. Executor, KV Cache & Step Rollback *(PyExecutor / KV Cache / Spec-Dec owners)*
- **KEEP:** Deferred prefix-cache commit (`DESIGN.md:392`); clean `PROPOSE -> INSTALL -> COMMITTED` step drain before mutating live state.
- **ADD:** **1-step append-only KV cursor rewind** + undo of block-allocator allocations/frees, **variable-length MTP** draft state, **KVBM** partial offload/onboard copies, and **double-buffered Mamba / standalone drafter** state; **disaggregated decode** NIXL KV transceiver re-registration across membership epochs; beam search, guided decoding, and multimodal recovery.
- **CHANGE:** Replace full-request survivor KV recompute (2 to 5 s R1, untenable at 64k to 128k context) with 1-step cursor rewind for decode and chunked prefill.
- **REMOVE:** In-engine Rank-0 plain-stream continuation **when running behind Dynamo** (replaced by Dynamo Frontend Request Migration via explicit per-request error/migratable signaling).

### 5. Host Collectives & Attention-DP Scheduling *(Distributed / Scheduler owners)*
- **KEEP:** Millisecond crash cancel + **cut-round agreement** contract (`HostExchangeGroup`) for the per-step Attention-DP token-count / graph-bucket / dummy-step allgather; `MnnvlDist` as an optional fast intra-NVL72 backend.
- **ADD:** **Hierarchical tree RDMA** (`NIXL`/`UCX`, `O(log N)`) across racks with interior-node loss and tree cut-round recovery, plus **external Dynamo KV routing** feeding independent per-rank schedulers (drops rank-0 request-payload broadcast and removes the 3x 32-GPU burst regression).
- **CHANGE:** Replace `O(N^2)` store polling (`StoreGroup`) and flat `MnnvlDist` fan-out past 32 to 72 GPUs.
- **REMOVE:** Rank-0 request-payload broadcast (under external routing) and single-rack MNNVL lock-in. Explicitly do **not** adopt Mooncake PG or flat `O(N^2)` NIXL writes.

### 6. Control Plane, Authority & Hang Detection *(Control Plane / Membership owners)*
- **KEEP:** Centralized authority off the per-token hot path, Pause -> Repair -> Resume (`PROPOSE -> INSTALL -> COMMITTED`) handshake, wait-for-graph sink attribution.
- **ADD:** **Off-GPU active-standby HA Authority** with (1) write-ahead epoch log before `PROPOSE`/`INSTALL`, (2) monotonic leader term tokens, (3) idempotent roll-forward `INSTALL`, and (4) replicated `StartupReplay` rendezvous store with reconnecting clients; **gray-straggler detection** (step-time / peer-lag telemetry); **chunked prefill + off-path grammar compile + non-GIL progress tracking** so `HANG_TIMEOUT_S` drops from 60 s to 5 to 10 s (aggregated) or 1 to 3 s (disagg decode); >32-rank multi-peer wait-evidence reporting.
- **CHANGE:** Move Authority + rendezvous store off GPU Node 0 so Node 0 / Rank 0 is no longer a SPOF.
- **REMOVE:** Single-process Node-0 Authority, non-reconnecting `TCPStore` dependency, and the 28.5 s authority-stall kill switch.

### 7. Launcher, Orchestration & Dynamo Shell *(Dynamo / K8s / Fleet Infra owners)*
- **KEEP:** Isolated 1-rank replacement startup + step-boundary admission (`StartupReplay` for fixed-N recovery); **degraded N-K serving** for hardware/node faults (contingent on physical GB200 tray-cut XID 149 -> 94/95 validation).
- **ADD:** **Kubernetes Scope B** operator/reconciler (Authority-gated respawn, never blind `restartPolicy: Always`), **NVML/DCGM GPU health gate** before respawn, **spare-node rejoin** (`IMEX_NODE_DISCONNECTED_GRACE_TIME` + CUDA 13.0 logical hostnames + dynamic node subgroups), **explicit state transfer** for planned elastic scale-up/scale-down, **Dynamo integration contracts** (per-request migration signaling, degraded-capacity/TPOT reporting upward to KV router, GMS for fast same-GPU software-crash restart, future multi-node Snapshot/GDS for spare-node cold starts), and a **physical GB200 mid-step tray-cut test**.
- **CHANGE:** Scope `StartupReplay` strictly to fixed-N recovery; use explicit state transfer for planned elastic resize.
- **REMOVE:** Custom per-node **Node Supervisor daemon** on Kubernetes (keep only for Slurm/bare-metal), Slurm-only Scope A same-GPU restriction, and Node-0 HTTP frontend SPOF.
