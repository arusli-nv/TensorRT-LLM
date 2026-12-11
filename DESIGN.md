# Wide-EP fault tolerance: design

The one design document of the project. Code: the PR stack (PR 6 head 37ad677020, PR 7 cut 9d128ea68b on
feat/wide-ep-ft-mvp e0875638c3); the symbols below hold there. Most `file:line` references were taken at the older
c29g 9e535f9087 and may be off by some lines; references with another commit name it. Benchmarks ran FT 4779f0509f
(DeepSeek-R1) and 4adb058bd8 (MiniMax M3, the stack plus main's M3 EPLB change and the M3 allowlist line).
"DeepSeek-R1" is the model; "PR R1", "PR R2", ... are pull requests. Companions in the code: the user guide
`docs/source/features/wide-ep-fault-tolerance.md` and the developer guide
`tensorrt_llm/_torch/distributed/membership/FAULT_TOLERANCE_DEVELOPER_GUIDE.md`. Measurements: `results/RESULTS.md`
and `results/DATA.md`, the final suite in `results/suite-draft.md`; job ids with their sources in
[Evidence](#20-evidence). Paths without a root are under `.wideep-ft-runs/claude/`; `open-items.md` is
`review/round-8/prcut/open-items.md`, `readout-batch-<job>` is under `logs/`. Abbreviations: `M/` =
`tensorrt_llm/_torch/distributed/membership/`, `RFR` = `tensorrt_llm/_torch/pyexecutor/rank_failure_recovery.py`,
`RFML` = `tensorrt_llm/_torch/pyexecutor/rank_failure_model_load.py`, `RFM` =
`tensorrt_llm/_torch/pyexecutor/rank_failure_memory.py`, `SUP` = `tensorrt_llm/llmapi/_llmapi_node_supervisor.py`,
`EER` = `tensorrt_llm/_torch/moe/fused_moe/eplb_expert_restore.py`, `KH` =
`cpp/tensorrt_llm/kernels/moe/communication/moeAlltoAllKernels.h`, `FTH` = `tensorrt_llm/serve/fault_tolerance_health.py`.

## Goal and scope
- Lose a rank (process crash, hang, or every process of a node) and keep serving at N-K on the same CUDA graphs;
  then serving is back at N: a failed rank is replaced automatically by its node supervisor, a lost node's ranks
  once an operator runs `trtllm-llmapi-launch --rejoin-node`. One flag: `enable_wide_ep_fault_tolerance` (RISE).
- Whole-node loss (user), scope (A): every process of our deployment on a node dies (ranks, node supervisor) while
  the launcher's per-node pieces survive (prted, a kubelet); the operator's relaunch goes through the surviving
  launcher piece (on Slurm a one-task step of the same job).
  Scope (B), the launcher's pieces dying too, is supported later if standard customer deployments face it (the
  launcher probe in Evidence tells what it needs).
- FT off = main. FT on, healthy = about FT off, judged by the healthy-cost bar in
  [User decisions](#user-decisions-fixed).
- Node 0 is the whole control plane (rank 0, the authority and its store). Its loss, or a network stall on it or a
  stall of the authority (CPU starvation included) longer than 28.5 s, ends the deployment (always at 30 s; see
  [Membership](#3-membership)). Node-loss coverage (nodes-1)/nodes assumes failures spread evenly over nodes; rank 0
  carries the most host work, so software failures may cluster there.
- Out of scope: hardware loss (including a GPU left unusable after its process ended, such as an Xid, which NVML's
  process list does not show), losing rank 0 or node 0, CFT, disaggregated serving, attention TP, sleep mode, KV
  connectors, KV cache compression (`kv_cache_compression_config`), Staircase targets, `enable_lm_head_tp_in_adp`,
  userbuffers (all rejected at startup with the reason; the full list is in
  [Requirements](#14-requirements-and-rejected-configurations)). `modeling_v2: auto` falls back to the built-in model.
  A replacement restarts on the same GPU in the same job; moving a rank to another GPU or node is not supported yet
  (nothing in the design prevents it later).

## User decisions (fixed)
Fence path only (no CFT). Unbacked spare slots (no physical memory while healthy). Separate authority process
(RISE coordinator) started by rank 0. Same CUDA graphs. Recovery to N with a replacement. Failure domain: a node.
Process-level failures only. Narrow first target, extensible later (Staircase).

Later decisions, each fixed:
| Date | Decision |
|---|---|
| 2026-11-11 | Hang timeout 60 s (hang-pause criterion <= 65 s) |
| 2026-11-13 | Host collectives: `MnnvlDist` over the NVLink host exchange is final; NCCL is not pursued (mentor-approved). Mooncake-style process groups are a follow-up only |
| 2026-11-13 | Restart scope: the node supervisor restarts a failed rank automatically; restarting a whole node is manual (operator or orchestrator), with `trtllm-llmapi-launch --rejoin-node` |
| 2026-11-13/14 | Benchmark method: TRT-LLM's standard serving benchmark on reference configs, FT off vs FT on interleaved on the same nodes, mean and 95% CI, the same method for healthy, failure, recovered and node rejoin. Priorities: (1) FT off = main, non-negotiable; (2) healthy and recovered FT on as good as FT off; (3) throughput and latency during recovery. Node 0 as a single point of failure is accepted |
| 2026-11-16 | The healthy cost is fixed (redesign if needed), not only documented; quality over the PR date |
| 2026-11-16 | This feature replaces main's earlier Wide-EP FT mode (`wide_ep_ft.py`, `TLLM_FAULT_TOLERANCE_MODE`, `ep_group_health` injection, the host-side AlltoAll watchdog). The mentor (author of #13404, #15524) hands over ownership. Done by PR R1, PR R2 and PR S9; in the current code the old mode still exists and FT rejects it ([section 11](#11-ft-off--main-and-mains-earlier-ft-mode)) |
| 2026-11-17 | FT runs only the fence transport of `NVLinkOneSided`; sentinel support is the next step, documented as a limit |
| 2026-11-17 | Host-exchange wait: spin up to a bound (150 ms, above the DeepSeek-R1 prefill skew), then sleep; idle waits keep the short spin |
| 2026-11-17 | **Healthy-cost bar**: the final chain benchmark on the final build, DeepSeek-R1 DEP16, n = 6 pairs, reported as measured with its causes attributed. It supersedes the 2026-11-11 Gate 1 (DeepSeek-R1 DEP32, >= 10 pinned pairs, < 1%) and the 2026-11-13 internal +-2% gate |
| 2026-11-17 | All-to-all ordering fix (store buffering on the incomplete-round word): the writer marks with a system-scope CAS and `fence.sc.sys`; the reader runs one `fence.sc.sys` and word check per step (`check_step`, after the forward), not one per combine call. Bound: <= +3 us per step; combine per call no slower (upper 95% CI <= +0.2 us) (user) |
| 2026-11-17 | Early incomplete-round load in sanitize/prepare-combine and the L2 prefetch of the rank mask ride with the ordering fix; kept only if the decode a2a pair is measurably faster (upper 95% CI < 0), else both are dropped (user) |
| 2026-11-17 | No packet tear check in the host exchange: it relies on aligned 8-byte copy-engine transactions, stated in hostExchange.cpp and PR D's body; no tear in 3.8e9 polled packets (4 KiB and 64 KiB slots), while a 4-byte-split control tore 5.1e8 (job 9125469) (user rule, tear test) |
| 2026-11-17 | Benchmarks run the fence transport in every arm (main, FT off, FT on); RESULTS states this baseline and the sentinel-to-fence switch cost; sentinel support under FT is a follow-up (user, mentor) |
| 2026-11-17 | The chain benchmark is paused and re-run (n = 6) on the final code: the FT-on decode cost rose from +1.1% (6ab980abda) to +3.7% (cbe98d2b24, c32 G) (user). Done on fd43f0818d: FT on vs off output tok/s -1.13% [-2.29, +0.03], decode step +0.88% [+0.82, +0.95] (logs/c33-perpr-builds.txt:242) |
| 2026-11-17 | The hang rule honours main's hang-detector pause on every rank (the paused report reaches the authority before the paused call); a pause that never returns is a stated limit and a follow-up (tutor, under the class-4 rule) |
| 2026-11-17 | Seven feature PRs (A-G) and the PR plan figure as cut (user) |
| 2026-11-17 | The stack is based on feat/wide-ep-ft-mvp e0875638c3, the branch head after the mentor's fast-forward (user, mentor) |
| 2026-11-17 | The R1 accuracy run stays on c32 G; it is re-run only if the decode-cost fix changes model math; c33's crash + rejoin e2e covers correctness on the failover path (tutor) |
| 2026-11-18 | The all-to-all ordering fix ships as one reader fence and word check per step (option C) at its measured cost, +3.5 us GPU and +14 us host per step (9128970), above the 2026-11-17 bound of +3 us; accepted after data for correctness. Capturing the check in the decode CUDA graph is a follow-up (user) |
| 2026-11-18 | The fresh-process slow-step burst is main's behavior; documented, not investigated further (user) |
| 2026-11-18 | R1 accuracy judged by a pre-registered non-inferiority test (K = 12 passes per phase, per-question means, 0.5 pp margin, Bonferroni over 2); the paired McNemar test is invalid under non-deterministic greedy serving (user) |
| 2026-11-20 | The rejoined-phase dip of 9197048 (lower bound -0.578 pp vs the -0.5 pp margin, recorded FAIL) is within noise; no K rerun (user; open-items.md:235-236). The suite's own correctness job decides R1 (9247238, PASS) |
| 2026-11-20 | Second model: MiniMax M3 (mentor); Qwen3-235B stays a finished extra (user; open-items.md:231-237) |
| 2026-11-20 | Final benchmark plan: DeepSeek-R1 and M3 at DEP16, main vs FT on interleaved in each job, 3 jobs per EPLB mode (none, offline, online), 32 and 128 requests per GPU; crash, hang and node loss per FT run; warm restart of main as the baseline; pre-registered before data (user; review/round-8/final-suite-prereg-v2.md, from logs/from-tutor.md:7284-7310). It supersedes the 2026-11-17 healthy-cost bar |
| 2026-11-21 | GSM8K decides M3 correctness; the ABORTED test case stays (user; open-items.md:255-258) |
| 2026-11-22 | M3 runs the sparse-attention implementation msa with BF16 KV in every suite job; the triton-implementation M3 runs are reported as such (user direction, amendment 8am; final-suite-amendment-1.md:343-366) |
| 2026-11-22 | Headline absolute throughput is R1 main with real MTP acceptance; the judged FT-vs-main percentages use forced acceptance, TRT-LLM's perf-sanity setting (user; suite-draft.md:15-17) |
| 2026-11-22 | Recovery keeps recomputing every request of the aborted step; rolling back only that step is decided from the M3 msa post-loss split (survivor recompute vs re-runs vs queueing) (user; suite-draft.md:18, open-items.md:366) |
| 2026-11-23 | Decided from that split: recompute stays. On M3 msa the survivor recompute takes 3.0-5.6 s per loss (R1 2.2-4.9 s), under the pre-stated bar of about 10 s; no request is re-run and queueing is confined to the recompute. Rolling back only the aborted step stays in [Later](#18-later) as an optional optimization (tutor, review/round-8/m3-msa-failover-analysis.md) |
| 2026-11-22 | Benchmark harness: one last version with the listed fixes, then archived after the suite (user; open-items.md:365) |

## Rules
- Touch main only where a dead or new rank breaks it; each commit reports lines in main's files separately.
- Reuse main first (`Distributed`, EPLB and its host weights, `CUDAVirtualMemoryChunk`, `_handle_errors`, the recompute
  path, the metrics collector, `StoreComm` / `StoreDwdpGroup`, the hang detector's paused state).
- Verify every claim in code or by a test; red-team findings are leads.

## Narrow first, extensible later
- First target: DeepSeek (DeepSeek-V3-Lite, then DeepSeek-R1; BF16 with Cutlass or NVFP4 with Cutlass or CuteDSL), pure
  attention DP, `NVLinkOneSided` fence path, PyTorch executor, `mpirun --enable-recovery`, one NVL72. Anything else is
  rejected at startup with the reason.
- Allowed architectures (`SUPPORTED_ARCHITECTURES`, `tensorrt_llm/_wide_ep_fault_tolerance.py:32` at 37ad677020 and
  9d128ea68b): `DeepseekV3ForCausalLM`, `Qwen3MoeForCausalLM`. MiniMax M3 (`MiniMaxM3SparseForCausalLM`) is allowed
  only on the M3 test ref 4adb058bd8 ("admit MiniMax M3"), which needs main's M3 EPLB change first. Adding a model
  needs no FT code beyond the allowlist line; Qwen3-235B (9217393, RESULTS.md:256-271) and M3 (9269542) ran crash
  and rejoin with no other FT change.
- Generic layer (no model or backend knowledge): membership and authority, host collectives behind `Distributed`,
  executor failover / continuation / rejoin, `/health`, metrics, flag. Staircase runs in the same `PyExecutor` and
  `Distributed`, so this layer carries over.
- Backend contract, as properties. Generic code has no class checks: communication binds through the duck-typed
  `bind_execution_state(MoeExecutionState)` (`BindableCommunication`), called for every MoE layer by `prepare_model`
  (`RFML`) before weights load; a MoE backend declares spare-slot support through main's `can_implement` contract
  (`MoEStaticCapability.supports_spare_slots`, `MoERejectReason.SPARE_SLOTS_UNSUPPORTED`), so automatic selection
  falls back to a supported backend with one warning, as with EPLB; an explicitly pinned unsupported backend is an
  error (user, 2026-11-17).

| Property | Communication must | Today (`NVLinkOneSided`) |
|---|---|---|
| Membership by pointer | read the active rank mask from a fixed device address, so captured graphs follow a change | `MoeExecutionState.active_rank_mask`, written in place at install |
| Stop on abort | poll the abort state inside every wait on a peer | `MoeExecutionState.abort` (pinned host words) |
| Never consume an incomplete round | mark a round an abort cut short; never use its outputs | incomplete-round word; `rearm` at INSTALL |
| No late writes after INSTALL | no write from a former member reaches memory a survivor reads | late-write remap (`MembershipWorkspace.remap`), MNNVL specific; an RDMA transport would revoke memory keys |
| Wait evidence | report the round flags it waits on | waited flags in the abort state, reported as `waited_flags` |

| Property | MoE backend must | Today |
|---|---|---|
| Tune active slots only | profile only active slots (`tuner_layout_kwargs`) | Cutlass, CuteDSL NVFP4 grouped GEMM |
| Workspace independent of spare slots | size workspaces by active slots | Cutlass, CuteDSL |
| Unbacked spare storage | keep spare-slot weights in the shared storage (`create_spare_slot_weights`, `create_spare_slot_storage`) | shared code in `impl_blocks.py` |

| Backend | Lacks | Outcome |
|---|---|---|
| `NVLinkOneSided` + Cutlass (BF16, NVFP4) or CuteDSL NVFP4 | nothing | supported |
| TRTLLM-Gen; CuteDSL with locality domains or SM107 | spare-slot tuning (profiles every local slot) | not selected (`can_implement`, `SPARE_SLOTS_UNSUPPORTED`): falls back with a warning, error if pinned |
| DeepGEMM (so FP8 DeepSeek-R1) | workspace rows for every local slot | not selected, as above |
| Other quantizations on Cutlass (FP8 block scales, W4A16 NVFP4, ...) | `supports_spare_slots` on the quantization method | rejected at `MoEWeightOwnerMixin.create_weights` |
| DeepEP, other communication without `bind_execution_state` | mask, abort state, fence | rejected at model load (`moe_comms`, `RFML`) |
| MegaMoE (communication inside its kernels, `comm` None) | kernels honoring mask, abort, remap | rejected at model load |

- Staircase is not supported (rejected at startup); the contract only keeps the door open for it and other backends.
- Expert restore is behind a per-target restore (`EplbExpertRestore`: `plan_expert_restore`, then
  `restore_lost_experts`; every rank checks its plan digest against the lowest active rank's). The record carries
  one generic epoch; backends derive their counters from it.

## 1. Overview

```text
  healthy, N ranks --crash / hang of a rank-------------> degraded, N-K (same CUDA graphs)
        ^          --every process of a node dies------> degraded, N-K; the node's ranks given up
        |                                                         |
        +--- replacement on the same GPU, same job, admitted -----+  automatic for a rank;
                                                                     for a node once the operator runs
                                                                     trtllm-llmapi-launch --rejoin-node
  one flag: enable_wide_ep_fault_tolerance                         FT off = main
```

```mermaid
flowchart LR
  subgraph N0[node 0]
    A[authority: membership record + rendezvous store] --- R0[rank 0 + HTTP frontends]
    S0[node supervisor 0] --> R0
  end
  subgraph Nk[node k]
    Sk[node supervisor k] --> Rk[ranks of node k]
  end
  Rk -- liveness connection: reports up, record down --> A
  Sk -- liveness connection: node view / node report --> A
  R0 <-- host collectives over MNNVL memory, active rank mask --> Rk
  R0 <-- all-to-all, mask by pointer, abort state --> Rk
  S0 -- SIGTERM ends a failed job --> L[launcher: mpirun --enable-recovery]
```

| Process | Owns | Ends when |
|---|---|---|
| Authority (node 0) | membership record, rendezvous store, hang decision | every client left after SHUTDOWN or ABORTED (at most one hang timeout) |
| Rank r | its share of the model; the membership client thread | excluded, deployment ends, or its supervisor dies (parent-death signal, `_exec_rank` in SUP) |
| Node supervisor | starting and replacing its node's ranks; the node's host weights; node 0's ends a failed job | deployment ends, or its node is lost |
| HTTP frontends | requests; `/health` as on main; `/fault_tolerance_status` and metrics from a 1 s status refresh (launcher frontend; attached frontends forward to it) | the server ends |

- Safety never relies on a failed process stopping: its all-to-all writes land in remapped-away memory, its host
  packets in segments nobody reads, its reports carry an old incarnation, and the router sends it nothing.

## 2. Why the host side leaves MPI
On main, membership is fixed at launch; a dead rank hangs the next host collective or all-to-all (the hang detector
aborts after 300 s); a restarted process becomes an unrelated job; the proxy and `propagate_hard_kill` end the job on
one worker's death. Open MPI 5 (ULFM) shrinks to survivors but cannot admit a process started outside the job:
respawn after a replacement dies hangs across nodes; connect/accept between two mpiruns, a singleton client and a
shared DVM all failed. torch/NCCL/gloo groups are fixed (an NCCL abort and rebuild adds ~1.7 s per change on 1x4, and its per-step
collective is slower). So with FT on:
- every rank is its own one-process MPI world (`rank_env` in `M/records.py`: launcher variables removed, Open MPI's
  shared-memory transport off), so it fails and restarts alone; the launcher's MPI job only places the node
  supervisors;
- the startup collectives go through the rendezvous store (`StoreGroup`, set as `mpi_comm()` and the MPI world by
  `set_mpi_world_comm` in `_utils.py`), on main's store collective `StoreComm` (`modules/dwdp/rendezvous.py`);
- the per-step host collectives run over MNNVL memory with an active rank mask (`MnnvlDist` behind `Distributed`,
  installed by `Distributed.set_implementation`; the `HostExchangeGroup` seam keeps another transport possible);
- no NCCL or MPI communicator spans ranks.

## 3. Membership

### Record and transaction
- Record (`MembershipRecord`, `M/records.py`): generation, state, active rank mask, resume state (iteration, epoch),
  incarnations, joining ranks, `given_up_mask`, `reason`.

```text
 STARTING --every rank started--> COMMITTED;   any failure while STARTING --> ABORTED
 COMMITTED --failure or ready replacement--> PROPOSE(gen+1) --all READY--> INSTALL(resume) --all INSTALLED--> COMMITTED
 a failure or hang during PROPOSE or INSTALL restarts the transaction with the larger failed set
 rank 0 in the failed set, or a survivor's FAILED --> ABORTED;   rank 0 shuts down --> SHUTDOWN
```
- READY carries where the rank paused. INSTALL carries the resume state: the survivors' furthest paused iteration
  and the epoch after their latest paused epoch; if a newer PROPOSE replaced an INSTALL some survivor had not reached,
  every rank resumes from that epoch again (`Authority._resume_epoch`, `M/authority.py:330`), so ranks that already
  installed it stay consistent.
- INSTALLED is sent only after the whole install succeeded, so COMMITTED means every survivor restored. A survivor's
  FAILED (its spare slots cannot cover an expert, its plan differs, its KV cache cannot lend the memory) ends in
  ABORTED. A joining rank's FAILED leaves it out through a new PROPOSE; there is no separate outcome.
- The authority checks no placement: in INSTALL the active ranks gather each other's slots over the host
  collectives and each plans the restore from them ([Failover](#6-failover-to-n-k)).
- ABORTED ends the deployment: ranks exit 1, `/health` fails through main's fatal path, the launcher frontend's server
  shuts down once its status reads `failed`, node 0's supervisor ends the job. After ABORTED (or rank 0's exit) the
  authority keeps its store until every active rank left, for at most one hang timeout.

### Liveness, heartbeat, authority silence
- Ports: the authority uses two, the rendezvous port for the store (`TLLM_FAULT_TOLERANCE_RENDEZVOUS`; when the
  server starts the ranks itself it reserves a free loopback port until the authority binds it,
  `M/startup.py:136-147`) and a liveness listener on any free port, published under `LIVENESS_KEY`
  (`M/authority_process.py:139-148`). A rendezvous port in the ephemeral range only logs a warning.
- One TCP connection per rank, and per node supervisor, to the liveness listener; the kernel closes it on process
  death; forked children close it (`close_in_forked_child`). The first line is a hello (HMAC token, rank, replacement
  flag); a wrong token or no hello within `HELLO_TIMEOUT_S` (10 s) closes it.
- Up: each rank's membership client thread sends a report every `REPORT_INTERVAL_S` (0.5 s). Down: the record on
  change; an empty heartbeat line to a rank sent nothing for `HEARTBEAT_INTERVAL_S` (1 s) (`M/records.py:43, :47`;
  `AuthorityProcess._send_heartbeats`, `M/authority_process.py:294-299`). Node supervisors get no heartbeat (their
  ranks end the deployment).
- A rank that hears nothing for `AUTHORITY_SILENCE_TIMEOUT_S` = `HANG_TIMEOUT_S / 2` (30 s), or whose connection
  closes outside SHUTDOWN, exits. So the ranks outlast an authority stall of up to 28.5 s (30 s less the 1 s
  heartbeat and 0.5 s report intervals); a stall of 30 s or more always ends the deployment.
- Dead = connection closed (a crash closes it at once), or TCP keepalive gave up after `DEAD_TIMEOUT_S` (60 s:
  idle 30 s, then 6 probes 5 s apart, and `TCP_USER_TIMEOUT` 60 s for a send never acknowledged; `keep_alive`,
  `M/liveness.py:81-91`), set on both ends (`M/authority_process.py:368`, `M/liveness.py:130`), so a silent node is
  declared dead without its help. A cut-off rank hears no heartbeat and exits after 30 s, before the authority
  declares it dead; its replacement starts only after that and a COMMITTED record that excludes it.
- A connection whose peer reads nothing while more than 4 MiB wait to be sent is closed (`_MAX_UNSENT_BYTES`,
  `M/authority_process.py:68, :315`); the rank counts as failed, for a node supervisor every rank of its node.

### Hang rule
- Hung = the end of a wait-for chain (`_chain_ends`, `M/authority.py:52`) that made no progress for
  `HANG_TIMEOUT_S` (60 s). Waited on = named by an active rank's fresh report (host-collective, store or kernel wait),
  or, in PROPOSE and INSTALL, not replied yet. A cycle cannot form among running processes, because collectives send
  before they wait; a fault beyond process failures that forms one loses all its members.
- Progress = the rank's iteration, install steps, and the rounds its peers wait for it in (all-to-all round flags,
  host-collective epochs: `RankReport.waited_flags`, `.waited_epochs`), so a long step whose rounds advance is not
  hung. A kernel wait names a peer through the abort state's `waited_flag`: each lane waits on peers `lane`,
  `lane + 32`, ... in turn and publishes only the peer it currently waits on (`KH:46, :61`). So with more than 32
  ranks, two hung ranks 32 apart are excluded one hang timeout apart (the second is named only once the first is
  gone; a documented limit). Fresh = report sequence moved within half the hang timeout. Idle (main's `HangDetector.paused`) exempts any
  rank whose last report says paused, while COMMITTED, also once its reports stop (the paused call may hold the GIL
  the membership client needs; the paused report is sent before the paused call). Each rank pauses main's hang
  detector while in a transaction, so the exemption counts only outside a change. Limit: a paused call that never
  returns while its process lives is never removed as hung; the ranks waiting on it stall until main's hang detector
  on a waiting rank fires (a follow-up, 2026-11-17 decision).
- A stopped process (SIGSTOP mid-kernel or mid-host-wait) stops its membership client too; its last report then names
  no rank and expires, so the healthy ranks waiting behind it stay. A rank stopped inside a paused call keeps the
  exemption above.
- Startup: during the first startup the same rule runs with `RENDEZVOUS_TIMEOUT_S` (1800 s, `M/records.py:59` at
  37ad677020; a large MoE model can load and tune that long between two startup collectives) in place of the hang
  timeout, progress = startup collectives completed; a hung rank aborts the startup. A node supervisor not connected
  within `NODE_SUPERVISOR_TIMEOUT_S` (60 s) ends the startup.
- Hang bound, used everywhere: a hung rank is excluded the hang timeout plus about one report interval (0.5 s, also the
  authority's decision period) after its stall starts. The stall starts at the first wait on it while its reports
  advance, or at its last report once they stopped. The transaction's detected time is that stall start; the
  authority publishes the earliest current stall (`stalled_seconds`). Startup check: all-to-all kernel timeout >= 2
  hang timeouts (`check_supported`, `RFML`), so no kernel times out first.
- Admission deadline: a joining rank that waits on no peer and makes no progress for `ADMISSION_TIMEOUT_S` (20 s) is
  left out, so a stalled replacement pauses the survivors far less than a hang timeout.
- Host work: a step's host work counts toward the hang timeout on every rank, and on rank 0 a false hang ends the
  deployment. Bounded by the batch: request fetch, attention-DP routing, scheduling, the host part of sampling,
  responses; EPLB updates run on their own thread; tokenization runs in the server's processes. Not bounded, inside a
  step: a guided-decoding grammar compile for a new guide (`GuidedDecoder.build`) and user logits processors. A LoRA
  adapter's first load runs on rank 0's request path, outside the step.
- The hang rule has an exhaustive small-N test (`test_membership_hang_rule.py`) and a randomized one
  (`test_random_interleavings_keep_invariants`).

### Trust model
- Every value a process sets in the rendezvous store carries an HMAC-SHA256 tag of key and value under a key derived
  from the shared secret, checked before any caller parses or unpickles it (`SignedStore`, `M/signed_store.py`;
  `UnsignedValueError`). Values above 4 MiB (the startup record) are stored in chunks (`_CHUNK_BYTES`,
  `M/signed_store.py:33`), below TCPStore's 8 MiB value limit. Arrival counters (`add`) are not signed.
- The shared secret (`TLLM_FAULT_TOLERANCE_SHARED_SECRET`, >= 32 bytes hex, from the environment, never argv) also
  derives the hello token and the host-weight names. On one node the store and the authority listen on loopback only
  (`M/startup.py:144-146`); on several nodes a loopback rendezvous address is rejected (`M/startup.py:203`).
- A process that reaches the store port can delay or disrupt the deployment (counters, deletes, replays), not run code
  in it; the deployment needs a trusted job network. `SignedStore` is separate from main's `serve/record_signing.py`
  (JSON records for the etcd cluster store; sharing it would add a `_torch` -> `serve` import).

## 4. Host collectives

```text
 rank r: one send slot (epoch e) --source pitch 0, one cudaMemcpyBatchAsync--> its row in every peer's segment
         active rank mask selects rows; failed rows map local scratch
 wait:   one native call per round, GIL released once; polls headers, then rows still missing;
         spin <= 150 ms, then sleep 100 us doubling to 1 ms; returns on completion or the wake word
```
- `MnnvlDist` implements main's `Distributed` over MNNVL memory: one segment per rank (back to back, so one strided
  copy reaches every segment), two parity slots, epochs, the active rank mask. Methods without a meaning here (pp, cp)
  raise; a direct `tp_comm` use fails under FT. `test_mnnvl_dist_overrides_every_host_collective` (CPU) fails when
  main adds a host collective `MnnvlDist` does not override.
- A gather keeps rank indexing: a failed rank's entry is None (zero rows for numeric gathers). A vote or count that
  must skip failed ranks says so with `active_only=True`, a keyword of `Distributed`'s `tp_allgather` and
  `tp_allgather_int64`; `MPIDist` and `TorchDist` take and ignore it.
- Wait (`wait_for_slots`, `cpp/tensorrt_llm/nanobind/runtime/hostExchange.cpp`): one C++ call per round sends, polls
  epochs and the wake word, and releases the GIL once, as an MPI collective does. Pacing: a step's wait polls back to
  back for `_SPIN_S` = 150 ms, longer than the normal prefill imbalance between ranks, so a late rank's packets are
  seen as they land; an idle wait (until the next request) spins `_IDLE_SPIN_S` = 20 us; after the spin the wait sleeps
  100 us doubling to 1 ms, so a wait on a failed rank neither spins a core nor keeps a copy engine busy
  (`MnnvlHostExchangeGroup`, `mnnvl_host_exchange.py:160-165, :314`; `kMinSleep`, `kMaxSleep`, `hostExchange.cpp:79-83`).
- Send: a rank fills one pinned send slot; every row it sends to reads it with a source pitch of 0, expanded into one
  `cudaMemcpyBatchAsync` per round with `cudaMemcpyFlagPreferOverlapWithCompute` (as main's `asyncUlyssesOp.cpp`), so
  copies run on the copy engines and take no SMs. One native packet decoder (`unpack_payloads`,
  `unpack_payloads_into`); a payload that fits the header poll (1 KiB) arrives with the header.
- On a change, waits are interrupted after a final poll; INSTALL maps fresh segments whenever a former member may
  still write into them (handles through the rendezvous store; a gather follows the zeroing), so the interrupted round
  finishes over the new membership.
- Lockstep invariant: survivors are at most one round apart, the change runs inside the round they stopped in, and a
  rank one round behind completes it from its peers' rows, so no rank undoes a result it already used (routing,
  votes). Unwinding to a common round would need a per-round acknowledgement on the healthy path.
- Known cost: every round is a header barrier (two slot sets allow one round of skew), so a broadcast's root and a
  gather's non-roots wait for the slowest rank, which MPI's do not.

## 5. A rank's phase in a membership change

```text
 SERVING --vote flags a change--> STOPPED --INSTALL rows mapped--> INSTALLING --past resume iteration--> RESUMING
    ^ ^<--vote flags none--------'                                   ^    ^------- newer change installed ----'|
    | '---------------------- INSTALL rows mapped (no vote yet) -----'                                        |
    '----------------------------------------------- COMMITTED -----------------------------------------------'
 JOINING (a replacement) ---------------------- COMMITTED admits it ----------------------> RESUMING
 any other move raises
```
- One enum (`_Phase`, `RFR:103`) and one table (`_PHASE_TRANSITIONS`, `RFR:124`); every move goes through
  `_set_phase` (`RFR:426`). Only the membership client thread moves JOINING to RESUMING; the executor thread makes
  every other move.
- "A change this rank has not installed" is a predicate (`_change_not_installed`, `RFR:450`), not a phase: an install
  in progress must still finish its collectives when a newer record arrives. The forward is paused while the phase is
  INSTALLING, RESUMING or JOINING, or while such a change exists (`pauses_forward`, `RFR:964`).
- The attention-DP forward vote under FT is `RankFailureRecovery.forward_vote` (`RFR:969`): one gather over the active
  ranks of the batch size plus two flags (a change not yet installed, a memory release).

## 6. Failover to N-K

```text
 t=0 failure   detect             PROPOSE                         INSTALL at the resume point                 COMMITTED
 |------------>|----------------->| abort state set, host waits   | KV shrink | remap | back slots + load/stage |--> recompute
  crash: socket closes (ms)         interrupted, step dropped,                                                 interrupted
  hang: hang timeout + ~0.5 s       READY                                                                      requests; release
```
1. PROPOSE: each survivor's membership client sets the abort state and interrupts the host-collective waits; the
   main loop drops the step, rewinds every output the dropped step appended (context rows, generation logits,
   additional outputs), and replies READY. In the kernels, an aborted dispatch counts no tokens from peers it did
   not see complete and marks the incomplete-round word of every active rank; an aborted combine reduces only the
   rank's own rows, which the round wrote, so the discarded output is finite. A rank whose all-to-all a peer's abort cancelled before it read the
   change's record waits for that record, up to the authority-silence bound, then discards the step; an abort with no
   such record ends the process (`_step_aborted`, `RFR:1038`; `accept_step`, `discard_failed_forward`).
2. INSTALL: fresh host-collective segments (INSTALLING); then at the top of the iteration past the resume iteration
   (RESUMING, `before_iteration` -> `_finish_install`, `RFR:649, :676`), where no forward or EPLB iteration runs:
   EPLB `abandon_iterations`; retire the overlap loop's in-flight batch (`PyExecutor.retire_inflight_batch`); queue
   interrupted requests for recompute; the request gather carries request ids and each active rank's own slots
   (`_gather_rank_state`, `RFR:728`); plan the placement; shrink the KV cache by the restore bytes; remap the
   all-to-all workspace to fresh memory at the same addresses among the survivors; restore the failed rank's experts
   into spare slots; rearm the all-to-all (incomplete-round word and workspace rows, gathered EPLB statistics
   included) and install the mask; reset EPLB statistics; reply INSTALLED.
3. COMMITTED: interrupted requests continue by recompute (main's KV v2 path; streamed tokens are kept; every rank's
   step is interrupted, so failing them would fail every request). Rank 0 fails, at resume, every outstanding request
   no active rank holds (one gather of request ids) instead of keeping a per-iteration request-to-rank table.
   Cost: each survivor frees the KV of every request in the aborted step and prefills prompt plus output again, about
   2-5 s on DeepSeek-R1 and 3.0-5.6 s on M3 with msa (review/round-8/m3-msa-failover-analysis.md; 37-69 s with
   the triton implementation, logs/m3-nk-analysis.v1/posthoc1.txt). Recompute stays; rolling back only the aborted
   step is an optional optimization in [Later](#18-later).

After the remap every active rank reruns main's `moe_a2a_initialize` (fresh pages, consistent flag value).

- Install errors (`_install_attempt`, `RFR:548`): a newer change restarts the install; a peer whose memory cannot be
  imported is waited on (named in the report), so the hang rule removes it; a failed own mapping, unplaceable experts
  or a KV shrink with nothing left to preempt reply FAILED (abort). Any other error ends the rank's process, which then
  fails over like any process failure.
- Restore plan input (one source of truth per slot): every rank plans from one merged placement in which an active
  rank's row is its own slots and an inactive rank's row is -1 (`agreed_placement`, `RFR:168`), gathered after the
  last EPLB abandon. Before any slot or workspace row is written, the active ranks allgather (plan digest, workspace
  row bytes); a rank whose pair differs from the lowest active rank's raises `ExpertRestorePlanMismatchError` and
  replies FAILED (`restore_lost_experts`, EER:754). A rank marks the slots a restore loads as -1 in its own view until
  the restore succeeds, so an interrupted restore is reloaded, never served.
- Restore slots (`plan_layer_placement`, EER:50): a missing expert takes an active slot an interrupted restore emptied,
  else an empty spare slot, else the slot of an extra replica of another expert (each expert's first replica stays),
  else the plan raises. Layers with one replica per expert first drop duplicate replicas.
- Restore target: a rank whose node does not keep the expert's host weights, then the rank with the fewest filled
  spare slots, then in a rank order rotated by layer. So the expert outlives a later loss of the node that keeps its
  host weights.
- Restore source: a target whose node keeps the host weights loads from /dev/shm; otherwise a live rank of a node that
  keeps them stages it through the target's row of the remapped all-to-all workspace (`_stage_slots`, EER:915). Staging
  runs after the remap (late writes cannot land in staged bytes) and after the digest allgather (the staging plan is
  part of the digest). EPLB never writes into the scratch chunk: back the slot, load, then `restore_placement`.
- Prefix reuse: main commits a context chunk's KV for reuse right after its forward is launched, and KV v2 cannot take
  a commit back. Under FT only that commit waits until the step is accepted: the executor runs
  `update_context_resources` inside `KVCacheManagerV2.deferred_context_commits()` (`kv_cache_manager_v2.py:10192`),
  which records each request's commit end, and the accepted step commits them (`ContextCommits`, `RFR:90`;
  `py_executor.py:5635-5646`). Outside the scope `_deferred_commit_ends` is None, so FT off is main's path. Cost:
  while healthy the commit lands one step later, so a request in the next step sharing the just-prefilled prefix
  misses reuse.

## 7. Rejoin to N

```text
 supervisor reaps the failed rank --> COMMITTED excludes it --> replacement starts (same GPU, same command)
   --> starts alone: membership {r}; startup collectives replay rank 0's record; KV estimation skipped
   --> reattach the node's host weights; adopt its predecessor's tuned tactics; warmup + graph capture
   --> joining_ready --> survivors stop at a step boundary (no abort) --> INSTALL: remap, mask bit, experts home
   --> COMMITTED at N; every rank unbacks its empty spare slots and returns them to the KV pool
```
1. Restart in place, automatically: the node supervisor starts the replacement on the same GPU, in the same job (it
   shares the job's IMEX channel), with the same command, once it reaped the predecessor and the membership no
   longer lists the rank. The replacement loads only after a COMMITTED record without its rank, so the survivors have
   released the memory they imported from its predecessor. The authority assigns the next incarnation at the hello,
   and admits a replacement only for a rank that is not active and has no open liveness connection
   (`AuthorityProcess._refusal`), so a replacement can never mask its predecessor's disconnect.
2. Isolated startup: the startup group (`StoreGroup`, `mpi_comm()`) and `Distributed` with members {r}; node splits
   and subgroups (MNNVL comm split, weight-loader node-local collectives, EPLB node split) exchange with r only, so the
   workspace opens with the N-rank layout and maps only its own segment. Also isolated: identity (no leader paths, no
   authority), `HostExchange.create`, node-local names, device choice. Fingerprint (version, checkpoint `config.json`)
   must match. No NCCL group is created.
3. Startup replay: rank 0 records the result of every startup host collective of `MnnvlDist` in call order, plus a
   few named values, and publishes the record with the fingerprint (`StartupRecord`,
   `tensorrt_llm/_torch/distributed/startup_record.py`). The replacement replays it by call index, checks its own
   payload at each call, and exits `REPLACEMENT_CANNOT_START` (78) with the diverging call's stack at the first
   difference; it is not restarted then. The startup group behind `mpi_comm()` is not recorded; a replacement's raises
   on a value collective, so a new main startup collective over `mpi_comm()` fails loudly. Main's files reach the
   record only through static hooks on `Distributed`, each a no-op while `Distributed.startup_record` is None:

| Hook | Why |
|---|---|
| `Distributed.rank_varying(name)` | payloads that differ per process by nature; the replay accepts a different own payload and still returns the recorded ones. Sites: `autotuner cache hits`, `measured tactics` (`autotuner.py`), `autotuner warmup skip vote` (`warmup.py`), `host cache tier quota` (`kv_cache_manager_v2.py`), `KV cache load sample` (`py_executor.py`) |
| `pause_startup_record` / `resume_startup_record` | the KV estimation runs only on original ranks and the tuning pass only on a replacement; neither is recorded. Pauses nest; the outermost resume on an original rank keeps the tactics tuned so far, which it publishes under `tuned_tactics/<rank>` (some MoE cache keys hold the rank's expert offset) |
| `agree_per_process(name, gather)` | a value agreed once at whichever step first needs it (steady-clock offset, startup-group split); recorded and replayed even while paused |
| `agree_rank_capacity(name, rank, capacity, gather)` | the replacement keeps its predecessor's KV quota (warmup shapes follow it); a lower own capacity fails, and a later restart may succeed. The host cache tier quota is the original ranks' minimum, replayed the same way |
| min/max `reduce_op` | a value below the recorded minimum (a capacity) raises; above the recorded maximum (a failed status) takes part, so the replacement fails with its own error |

   A replacement starts with main's own switches (`TRTLLM_SKIP_KV_CACHE_ESTIMATION=1`, native checkpoint I/O), adopts
   its predecessor's tuned tactics and runs its autotuner warmup alone; shapes first tuned in that pass may get a
   different tactic than the predecessor's, which is rank-local (no collective or CUDA graph depends on it).
   Values main derives from the estimation's profiling peak are replayed too: the KV budget through the device quota,
   and the FP8 context-MLA admission cap (`fp8_ctx_mla_kv_len_cap`, agreed once per process, so the replacement
   takes its predecessor's; `_agree_ctx_mla_kv_len_cap`, `pyexecutor/_util.py:926-945` at 37ad677020; tests
   `test_replacement_takes_predecessor_ctx_mla_kv_len_cap` and its FT-off case, `test_startup_record.py:569, :587`).
4. Reattach: the replacement maps the host weights its rank wrote before it failed, after a fingerprint check (layout
   hash written last, owner, mode 0600); a torn or foreign segment is replaced through main's recreate path.
5. Admission: no process leaves, so nothing aborts the all-to-all: ranks hold their steps from the next forward vote
   and stop in the next host-collective round; every step in flight completes (`test_only_removal_aborts_steps_in_flight`).
   Then the same INSTALL path as failover: fresh host-collective segments, remap over the active ranks plus the
   joiner, its mask bit, its experts home. Rank 0 hands its waiting queue to the joining ranks in one round only they
   read (`_hand_over_waiting_queue`, `RFR:753`); a joining rank reports no request ids. Every active rank, the joiner
   included, restarts the online-EPLB update plan at the resume point (without this rule ranks moved different
   layers and accuracy collapsed). Once serving resumes, every rank unbacks the empty spare slots and returns their
   memory to the KV pool at a step boundary agreed in the forward vote.
6. Retries and giving up (SUP): a replacement that ends before it served 600 s (`_HEALTHY_SERVING_S`, counted from its
   first COMMITTED listing) is restarted after a backoff of 1 s doubling (`_BACKOFF_S`, SUP:47, :704). A replacement
   with no startup progress for `RENDEZVOUS_TIMEOUT_S` (1800 s), or not connected 1800 s after it started, is killed
   and counts as a failure (SUP:525-543 at 9d128ea68b).
   After 3 failures in a row (`_MAX_FAILED_REPLACEMENTS`, SUP:49) the rank is given up (`given_up_mask`). A rank is
   given up at once when its node supervisor left, when a replacement exits 78, when a killed process is not reaped
   within 1800 s, or when its GPU is still busy after 1800 s. The deployment then serves degraded (`/health` 200).

### Returning a lost node (manual)
- A lost supervisor's ranks are given up (`AuthorityProcess._drop`, `M/authority_process.py:489, :518`) and the
  deployment serves at N-K. The operator starts the node's supervisor again in a one-task step of the same job and
  container, with the same secret, rendezvous and settings: `trtllm-llmapi-launch --rejoin-node <i> --nodes <n>
  <command>` (`trtllm-llmapi-launch:61-68`), which execs the supervisor with `--rejoin` (SUP:97-252). Node 0 is never
  returned.
- The authority refuses a second supervisor for a node while the old one is connected (`_node_refusal`,
  `M/authority_process.py:460`); the rejoining supervisor reconnects for up to `DEAD_TIMEOUT_S` (60 s). It exits 1 when
  nothing admits it, when the store's values are not signed with its secret, when the record is SHUTDOWN or ABORTED or
  the deployment has not started, or when the rank count is not `--nodes` x the step's GPUs.
- The new supervisor has no record of the old one's processes and kills none (they end through their parent-death
  signal). It starts a rank's replacement only once NVML lists no compute process on the rank's GPU (any process,
  since NVML may report another PID namespace's), polling up to `RENDEZVOUS_TIMEOUT_S` (1800 s), then the rank is given
  up; a GPU that NVML cannot check counts as a replacement that could not start. So no replacement starts on a GPU a
  cut-off rank still holds. Its node report clears the node's given-up ranks (`M/authority_process.py:456-457`), and
  their replacements rejoin in one membership change.

## 8. Launch and lifecycle
- `trtllm-llmapi-launch` runs once per node and runs the node supervisor: it starts the node's ranks (node rank x GPUs
  per node + GPU index) as its children (each execs `worker_node_main`), outside the launcher's MPI job, and replaces a
  failed one. A rank dies with its supervisor (`PR_SET_PDEATHSIG`; `_exec_rank` refuses to start otherwise), so a
  supervisor's end is its node's loss. On one node `NodeSupervisedMpiPoolSession` (`trtllm-serve`, LLM API) keeps rank 0
  in the MPI pool and one supervisor starts the others. A supervisor that shares its node with another exits at startup
  and names the launch line.
- Supported launcher: `mpirun --enable-recovery` (Open MPI 5 / PRRTE; on Slurm inside a `--no-requeue` allocation),
  run on node 0's host. Node 0's supervisor fails at startup unless that `mpirun`'s command line carries
  `--enable-recovery` literally (`_check_recovery`, `tensorrt_llm/llmapi/_mpirun_job.py:50`); PRRTE's own names
  (`recoverable`, `state_base_recoverable`) are not read; it only warns when the command line cannot be read.
  Supervisors started as several Slurm tasks are rejected (Slurm's PMIx plugin cancels the step when one task exits);
  the one-task step of a node return is allowed (`SLURM_STEP_NUM_TASKS == 1`). Kubernetes and other launchers are not
  supported (no code or test; startup does not reject them; the user guide says so). What the ranks cannot check
  (`--no-requeue`, one NVLink domain, IMEX in the container, GB200) the user guide states.
- The shared secret and the rendezvous address come from the environment; the server chooses both when it starts the
  ranks itself. The authority starts as an exec'd process without library or MPI initialization
  (`TRT_LLM_NO_LIB_INIT=1`, `MPI4PY_RC_INITIALIZE=false`), binds the rendezvous port and the next one (reserved by
  the server until then), and exits when the clients' connections close.
- A failed job ends by SIGTERM to `mpirun` on node 0's host, found from the PMIx server URI (`end_job_function`);
  `pterm` exits 0 and `PMIx_Abort` under `--enable-recovery` ends nothing, so neither is used.
- Clean stop: SIGINT to `trtllm-serve` on node 0 drains. A SIGTERM to `mpirun` stops without a drain (`mpirun` kills
  the supervisors within about 0.45 s, and PRRTE has no parameter that lengthens it); a SIGTERM to another node's
  supervisor counts as that node's loss.
- Host weights: one name per node and deployment, a pure function of the shared secret and the node index
  (`host_weights_name(node)` = `<TRTLLM_EPLB_SHM_NAME or moe_shared>_<16 hex>_node<i>`, `M/host_weights.py`), known
  before any rank starts. The supervisor owns their lifetime (`_unlink_host_weights`, SUP:920): it unlinks them at the
  first SHUTDOWN record while its ranks still map them (the kernel frees the pages when the last rank ends), at once
  in its SIGTERM/SIGINT handler, and when it stops the node's ranks.

## 9. Memory

```text
 device, one survivor                 healthy        INSTALL                       after release       after rejoin
 KV pool quota                        startup  -->   startup - backed - restore -> + empties back -->  startup
 spare slots                          unbacked       backed for restored experts   empties unbacked    all unbacked
 host, per node (static EPLB)         ring: the next node's experts in /dev/shm (pageable)
```
- Unbacked spare slots on `CUDAVirtualMemoryChunk`: one scratch chunk per process while healthy, own memory once
  backed (C++ `MoeLoadBalancer` with `fault_tolerance`; `UnbackedSlotMemory`). Unused spare slots cost no memory, no
  routing to them and no tuning change: the MoE autotuner tunes the active slots only (spreading tuning tokens over
  spares cost +5% in Phase 1). Three MoE helper kernels launch per local slot (main's `moe_kernels.cu:885-898`), so
  spares add idle CTAs there: ~0.3 us per MoE layer, ~0.02 ms per step on M3 (9 -> 12 local slots; 9289812
  `mech.txt:26,29,30`); passing the active slot count is a follow-up. Once backed, a spare slot is a normal EPLB slot.
- Spare slots per rank cover the largest recoverable failure (a node other than rank 0's, or one rank of rank 0's
  node): `ceil(min(largest_failure x slots_per_rank, experts) / (ranks - largest_failure))`
  (`spare_slot_count`, `_recoverable_failures`, EER:533, :563), added on top of `num_slots`. DeepSeek-R1 DEP32: 2 per rank, 32
  experts of a node into 56 spares on 28 survivors.
- Online EPLB keeps main's CPU update path (GPU copies there deadlocked a replacement): spare slots are host
  accessible like main's (GDRCopy-pinned VMM memory, each backed chunk pinned on its own) and unbacked while healthy;
  with FT on, the CPU copy uses `memcpyToDeviceAddress` (a slot keeps its device address); with FT off it is main's
  `memcpyToDevice` unchanged (`MoeLoadBalancer::mFaultTolerance` picks the path). Online EPLB needs CDMM mode and GDRCopy.
- The KV quota at every change is the startup quota minus exactly the bytes FT holds (backed spare slots, the
  restore), capped by the memory actually free (`RecoveryMemory.kv_cache_shrunk_by`, `RFM`), so repeated failures do
  not ratchet it down. Resize happens at INSTALL with every request suspended (`resize_gpu_quota`,
  `kv_cache_manager_v2.py:8599`). While the pages in use do not fit, the newest recomputable requests are preempted
  through main's recompute path (1, 1, 2, 4, ...), as the scheduler preempts under KV pressure; with none left the rank
  replies FAILED.
- Release: after COMMITTED, empty spare slots are unbacked and the pool grows back at a step boundary agreed in the
  forward vote (resizing suspends requests). Workspace rows remapped to fresh pages stay owed until the excluded
  process releases the old pages; CUDA has no event for that, so the pool grows into that memory when a check of free
  device memory, at most once a second (`_RELEASE_RETRY_S`, `RFM:41`), finds it free.
- Startup check (`check_largest_failure_fits`, `RFM:116`): shrink the empty pool by the largest failure's restore plus
  the workspace, grow it back, and reject with the remedies (the GiB the worst rank needs, the
  `free_gpu_memory_fraction` that passes, or "use more ranks").
- Host weights (main keeps them only with online EPLB): with static EPLB each node keeps the host weights of the next
  node's experts, replicas included (a ring: `next_node_experts`, `DeploymentHostWeights.keep_next_node_experts`), so a
  lost node's experts are on a survivor node; with online EPLB, whose placement moves, each node keeps every routed
  expert (`next_node_ranks` returns None). Expert coverage counts an expert if a survivor holds it, or a surviving node
  has its host weights and a spare slot is free. Startup rejects a node whose /dev/shm lacks room
  (`_check_host_weights_fit`, `RFML`) and lists the same user's leftover segments. Host weights stay pageable
  (page-locking gains nothing on GB200).
- Sizes (user guide): DeepSeek-R1 NVFP4, static EPLB on 8 nodes about 46 GB per node; online EPLB 366 GiB per node measured (peak Shmem, mem-<node>.log; main with online EPLB holds the same).

## 10. Serving, health and metrics
- Requests: survivors' interrupted requests recompute and keep their streamed tokens. A failed rank's request reruns
  on a survivor only if nothing streamed yet, at most once; otherwise it fails with error code `rank_failure`
  (`RankFailureError`, matched by type; HTTP 503 `ServiceUnavailableError` with no `Retry-After` header,
  `OpenAIServer.create_exception_error_response`; an `error` event once streaming; `overloaded_error` on
  `/v1/messages`). The client discards the output and sends the request again. A request pinned strictly to a failed attention-DP rank (`attention_dp_rank` without
  `attention_dp_relax`) fails: 503 `rank_failure` while a replacement may join, a plain error (400) once the rank is
  given up (`fail_unservable_requests`, `RFR:1079`). n > 1, best_of > 1 and beam search are rejected per request (400).
- `/health` is main's handler and reads no FT state: 200 while serving (healthy or degraded); 503 through main's fatal
  path once rank 0 ends. A refresh thread (`FaultToleranceHealth`, every 1 s, each store call timing out after 1 s,
  `FTH:60-61`) reads the status; the refresh that reads `failed` starts the server's shutdown (`_on_deployment_failed`),
  about 2 s after the failure (an estimate from the 1 s refresh and the 1 s store timeout; no test measures it). Probe `/health`, not `/health_generate`. Readiness behind a
  multi-replica load balancer comes from `/fault_tolerance_status` (`state` not `recovering`/`stalled`).
- `GET /fault_tolerance_status`: `state`, `authority_alive`, `stalled_seconds`, generation, `active_ranks`,
  `failed_ranks`, `replacements` (`pending` or `given_up`), incarnations, `last_transaction` (phases, `causes` per
  removed rank, abort `reason`).

| State (`FTH:79`) | Meaning |
|---|---|
| `healthy` | every rank serves |
| `recovering` | starting, or a membership change in progress (serving may pause) |
| `degraded` | some ranks failed; the rest serve |
| `stalled` | the ranks have waited 30 s or more on a rank that makes no progress (`_STALLED_STATE_AFTER_S`) |
| `unprotected` | the store has not answered yet, or not for 30 s; a further failure is not recovered |
| `failed` | ABORTED or the authority ended |
| `stopped` | shut down without a failure |

- Metrics `trtllm_fault_tolerance_*` (`state`, `stalled_seconds`, `active_ranks`, `failed_ranks`, `replacements` by
  state, `rank_restarts_total`, `membership_changes_total` by kind, `last_change_pause_seconds`) at
  `/prometheus/metrics`, on main's collector, also without `return_perf_metrics`. One log line per membership record
  and per transaction (the operator's audit trail).
- Targets: crash failover pause < 5 s; hang failover pause <= hang timeout + 5 s; rejoin pause on survivors < 3 s; back
  to N within the replacement's startup (reported).
- Measured against them (DEP16, 32 requests per GPU, 9 jobs per model; kill->commit from the server's records,
  readout-batch-9254316/aggregate.txt:668-696 for DeepSeek-R1, suite-draft.md:47-51 for both):
  - Crash: DeepSeek-R1 1.65-2.93 s, M3 0.79-1.58 s. Met.
  - Hang (60 s timeout): DeepSeek-R1 62.1-63.3 s, M3 60.9-61.8 s. Met.
  - Node loss (no target): DeepSeek-R1 5.58-6.88 s, M3 2.66-4.03 s.
  - Node rejoin: DeepSeek-R1 0.25-1.21 s over 9 rejoins (readout-batch-9254316/aggregate.txt:32-296). M3 with the
    triton implementation misses the target in 3 of 9 rejoins: 3.11 s (9250047), 3.26 s (9250298), 6.50 s
    (9250258); the rest 0.39-2.46 s (readout-batch-9257245/aggregate.txt:32-296). The excess is `propose_to_ready`:
    READY waits for the step in flight, and an M3 prefill step with that implementation takes up to 7.8 s
    (logs/c33-perpr-builds.txt:420). The M3 msa suite, whose prefill step median is 0.35x triton's (9268881),
    updates this line.

## 11. FT off = main, and main's earlier FT mode
- The FT path is chosen once, when a module is built or bound, never per call. With the flag off the per-step paths
  differ from main only by one `is not None` check per optional component, defaulted arguments main's code ignores
  (`active_only=True`, `tuner_layout_kwargs` `{}`, a null abort state), and one attribute read per op call. The KV
  reuse commit order and the attention-DP vote are main's.
- All-to-all: with FT off the kernels select `ENABLE_RANK_MASK=false` and main's prepare-combine and sanitize kernels;
  rank-mask mode (an incomplete-round word in the layout) is on only with FT or main's opt-in. In the kernel pointer
  structs the 4-word mask array becomes a mask pointer, an incomplete-round offset, an abort-state pointer and a
  reserved word, which keep each struct's size and `timeout_cycles` offset (static asserts, `KH:115-119, :146-149,
  :159-164`). FT-off SASS equals main's (checked by comparing builds, not by a test).
- Online EPLB with FT off: main's CPU copy path unchanged; every load-balancer change is gated on FT.
- `RankState` carries one more int (`num_in_transfer_requests`) in the attention-DP allgather, 0 except with
  `KVCacheAwareADPRouter` accounting for in-transfer requests.
- Main's runtime files read no FT environment switch: the flag and the startup group behind `mpi_comm()` carry the
  behavior (`StoreGroup.Split`, `.Abort`, `.membership`); a replacement sets main's own switches before it starts. Only
  the launch path reads `TLLM_FAULT_TOLERANCE_RANK`; a rank a supervisor started with the flag off is rejected
  (`check_node_supervisor_launch`). Main's hang detector kill calls `mpi_comm().Abort`, which `StoreGroup.Abort` turns
  into ending only this rank, so the authority runs the crash path.
- Fixes to main that the stack carries apply with FT off too; they are separate fix PRs (F1-F11).
- Main's earlier mode (`TLLM_FAULT_TOLERANCE_MODE=1`, or an `ep_group_health` / `wide_ep_ft_ep_group_health` injected
  through `ModelConfig.extra_attrs`, with the host-side `AlltoAllWatchdog`) is a separate mechanism in the current
  code. FT does not use it and rejects both (`check_supported`, `prepare_model`, `RFML`); FT creates its own
  `EPGroupHealth` and `MoeExecutionState`. In that opt-in mode the kernels read the mask through the device pointer,
  written only when it changes, and a CPU mask throws during CUDA graph capture. Per the user decision, FT replaces
  that mode: PR R1 makes the flag the switch and removes `wide_ep_ft.py` and the Python env var; PR R2 moves the mask
  to the device pointer for every caller and removes the per-call CPU mask, the graph refusal and the watchdog; PR S9
  removes the C++ env mode.

| Main mechanism | What FT needs | One mechanism |
|---|---|---|
| `EPGroupHealth` rank mask (#13404) | a mask the same graphs follow | reused; one device mask per health in `MoeExecutionState`, read by pointer |
| `AlltoAllWatchdog` (#15524) | waits that stop on a membership change | abort state with published waited flags; the watchdog leaves in PR R2 (it cannot see graph replays) |
| `HangDetector` (per rank) | which rank of a stalled chain to remove | two jobs on shared signals: the detector is local and fires on every waiter; only the cross-rank chain names the rank. Idleness is its paused state; its 300 s default stays above 2 x hang timeout + a report interval |
| `StoreDwdpGroup`, `mpi_comm()` | a group whose members change | `StoreComm` base shared by both; `StoreGroup` adds active members, interruptible wait, `Split`, `Abort`, the startup guard |
| `MPIDist` gathers | votes over active ranks | `active_only` keyword on `Distributed` |
| `_retire_inflight_batch_for_control` | retire the in-flight batch at a lockstep point | made public as `PyExecutor.retire_inflight_batch` (`py_executor.py:7282`) |

## 12. Healthy cost
Tuner layout: resolved once at weight finalization (`{}` with FT off, so the ops get main's exact arguments). FT-on
tuner keys equal main's: the ops hand the autotuner only the active slots' weights, so a layer with spare slots
profiles and caches the problem of a layer without them and reuses main's tuning cache (Cutlass:
`torch_custom_ops.py:313-319` at 37ad677020, 305a24a4df; CuteDSL NVFP4: 67f2d8e0cb, 326bf67fa6; tests in `test_moe_backend.py`
check that a layer without spare slots hits the same cache entries). One exception is a stated limit: without fused finalize the
CuteDSL grouped GEMM may pick its tuning bucket from all local slots (developer guide :463 at 9d128ea68b).

Healthy cost, FT on vs main, output tok/s, mean % [95% CI], n = 3 jobs per cell, main and FT on interleaved on the
same nodes in each job (DeepSeek-R1 NVFP4 and M3, DEP16, 1k/1k, MTP on with forced acceptance, fence transport in
every arm; reported, not judged; DeepSeek-R1 readout-batch-9254316/aggregate.txt:300-323, M3
readout-batch-9257245/aggregate.txt:300-323):

| EPLB mode | R1, 32/GPU | R1, 128/GPU | M3 triton, 32/GPU | M3 triton, 128/GPU |
|---|---|---|---|---|
| none | -1.33 [-1.45, -1.22] | -1.65 [-3.58, +0.28] | -0.28 [-0.43, -0.14] | -0.06 [-0.13, +0.00] |
| offline | -0.75 [-1.07, -0.42] | -2.53 [-5.05, -0.00] | -0.14 [-0.30, +0.02] | -0.09 [-0.12, -0.07] |
| online | -0.53 [-4.36, +3.29] | -1.37 [-3.71, +0.98] | +0.39 [+0.08, +0.70] | +0.17 [+0.13, +0.22] |

- Where the cost goes: about 0.13 ms per decode step, about 1% of a DeepSeek-R1 step, mostly the all-to-all reading
  the active rank mask in every MoE layer (1.5-2 us per layer, 58 layers), plus the per-step incomplete-round check
  (+3.5 us GPU, +14 us host, 9128970) (RESULTS.md:275-300, from the n = 6 chain: FT on vs off decode step +0.88%
  [+0.82, +0.95], tok/s -1.13% [-2.29, +0.03], logs/c33-perpr-builds.txt:242). M3 steps are longer, so the same fixed
  cost is a smaller share.
- Decode-only step, FT minus main at matched batch, DeepSeek-R1 at 32/GPU (the `[metrics]` lines of all 16 ranks over
  the before.0 windows; tutor-verified):
  - offline EPLB: +0.12 to +0.13 ms (+0.8%). Like for like, both arms run a load balancer; it matches the 0.13 ms above.
  - none: +0.31 ms (+2.1%) in all 3 judged jobs (9249363, 9249516, 9249520) and in the unforced 9269143. About 0.18 ms
    of it is the static load balancer FT requires and main without EPLB lacks
    (logs/r1-unforced-9269143/g0/02-none-ft/config.yaml:20-22 vs 01-none-main). This is the cost a user without EPLB
    sees; RESULTS states both numbers.
  - online EPLB: -0.10 to -0.23 ms, FT faster; not explained.
- At 128/GPU a remainder of 0.6-1.2 ms per decode step remains, growing with the batch. Tuner tactics are ruled out:
  one pinned main-first table per mode (`tactics-f8z15/r1-*.provenance.json`), and 0 per-key tactic differences
  between the arms' `autotuner.json` (9249363 1322/1322 keys, 9249510 and 9249359 1386/1386). The cause is pending
  amendment 8ao step 2, a 1-node all-to-all breakdown at 64, 128 and 256 tokens
  (final-suite-amendment-1.md:388).
- Launch flag: the judged main arms run `mpirun --enable-recovery`, the restart main arms do not; the 8ap check of
  whether the flag changes main's startup or steps is pending (final-suite-amendment-1.md:390-394).
- Arm order: per-cell order effects are within 0.76 pp for DeepSeek-R1 and 0.09 pp for M3 (post-hoc, n = 1-2 per order;
  suite-draft.md:33-34, logs/c33-perpr-builds.txt:400).
- Real MTP acceptance (DeepSeek-R1, n = 1, 9269143, preliminary): main 47.4k / 75.9k tok/s at 32 / 128 per GPU vs 53.3k
  / 79.3k forced; FT on vs main -2.3% / -1.7%; decode step time is the same either way (forcing only overwrites the
  accepted count after real verification). The rest of the forced-vs-real gap beyond acceptance (AL 1.945 vs 1.996)
  is main's attention-DP balancing (`enable_balance`, `timeout_iters` 60), which holds context requests until ranks
  align and idles slots once completions spread out (`py_executor.py:1129-1148` at e0875638c3; suite-draft.md:144-151).
  A queued n = 3 run (r1-unforced.sh.v2, on otherwise idle slots) replaces this line.
- Memory: spare slots map one scratch chunk; KV equal in both arms; host weights in /dev/shm per [Memory](#9-memory).
- Decode part (chain-era kernel measurements, older code): the masked, abortable all-to-all costs about +1.0 us per call (82% of the decode budget); spare slots
  cost nothing measurable. Hoisting the incomplete-round load in prepare-combine and sanitize and triggering the
  dependent launch before the combine's check (9096316) saved only ~0.16 us per call, so the code does not do it; the
  mask load before the grid dependency wait was never measured. Two dispatch-side fixes were measured against pre-registered rules
  (9116386 a: mask in registers; 9115604 b: block shared-memory copy). Neither met the decode combine guard (a: decode
  dispatch -0.648 us [-1.052, -0.018], combine +0.364 [-0.126, +0.628]; b: dispatch -0.136 [-0.412, +0.322], combine
  +0.464 [-0.026, +0.506]); both were faster at prefill. PR 3 ships as cut; candidate a is in [Later](#18-later):
  its measured gain is 0.648 us per dispatch call against a 0.364 us combine loss, inside the ~0.1 ms per step the
  mask read costs.
- Prefill part: a host-exchange wait whose spin ends before a lagging rank's packets land wakes up to ~0.8 ms late;
  the 150 ms spin covers the prefill skew (+0.002 ms measured), but that is at most ~0.04% of tok/s. The prefill
  excess of the older code (+32 ms per context iteration in lone-request ~1.4 s iterations at request-wave boundaries,
  12.7 vs 9.2 per run in 9059033-35) is run-to-run variation, not FT: in the C2 probe 9205423 (2 ABBA pairs) the
  slow-step bursts moved between arms and windows (FT off 38 slow steps, 0.94% of steps, in before.0; FT on 89, 0.64%,
  in before.1), and FT on vs off was -0.95% (pairs -1.36, -0.55), inside the shipped CI
  (logs/c33-perpr-builds.txt:227). Closed.
- Slow-step part: not reproduced in a second DeepSeek-R1 job (there the slow steps were context passes, equal in both
  arms); the fresh-process slow-step burst is main's behavior (2026-11-18 decision).
- After a failure (closed loop, 512 in flight, so the load per GPU rises): DeepSeek-R1 keeps 92.2-102.9% of
  proportional after a lost rank (crash or hang) and 106.4-116.2% after a lost node (readout-batch-9254316/aggregate.txt:670-696).
  The cause is CUDA graph padding, which main has too: graph batch sizes step by 8 (`llm_args.py:243` at e0875638c3).
  Healthy, 32 requests per GPU fill the 32 graph (decode step 15.05 ms). After one lost rank each GPU holds 34-35
  requests and runs the 40 graph (16.37 ms), so 15% of decode slots are padding: 91.9% of healthy predicted, 88.1%
  measured. After a node loss each GPU holds 42-43 in the 48 graph (17.84 ms): 84.5% predicted, 82.0% measured; the
  larger batch outweighs the padding, hence above proportional. The ~3 point residual is prefill; online EPLB adds ~5
  points by rebalancing (9249520 02-none-ft server.rank0.log; suite-draft.md:109-117). The same check for M3 is open
  until the M3 msa suite reports its N-K rows.
- Fence only: main's default ("auto") takes the sentinel transport at decode when the combine is BF16; FT stays on the
  fence (+5.65 us per call there). The DeepSeek-R1 benchmark configurations set `use_low_precision_moe_combine: true`,
  so main picks the fence there by itself (logs/readout-batch-9254316/aggregate.txt:330). The MiniMax-M3 configurations
  keep the BF16 combine, so main's default takes the sentinel at decode (up to 217 tokens per rank; job 9239880) and the
  benchmarks force the fence; the M3 switch cost is measured by job m3-switch-cost (amendment 8bc).
- One HTTP frontend (older code): DeepSeek-R1 DEP32 FT on was 57% below FT off in one run (8893651); a V3-Lite DEP4 load
  (FT on -2.5% vs off with one frontend, within noise; eight frontends +6.9%) did not reproduce it. Every suite run
  used 8 frontends per arm (readout-batch-9254316/aggregate.txt:327-328). Closed on the final code by 9273305
  (r1-one-frontend.sh.v1, amendment 8an): DeepSeek-R1 DEP16, mode none, one frontend in both arms, 3 pairs at 32/GPU.
  With one HTTP frontend (as main uses for --grpc, --port 0 and the resource governor) R1 serving is frontend-bound at
  about 30k tok/s in both arms (the launcher uses about one core); FT's decode step is +2.05% [1.90, 2.20], the same as
  with 8 frontends; throughput FT vs FT off +6.5%, n=3 pairs, CI [-24.7, +37.7] (inconclusive by noise, no FT penalty
  observed). The -57% of 8893651 does not reproduce.
- Startup-only, main's code: `HostMoeTensorSharer.finalize_layer_weights` runs `gc.collect()` per MoE layer, ~50 s per
  rank of DeepSeek-R1 load with FT on (older code); one collect after the last layer is in [Later](#18-later).
- Restart of main (warm page cache, kill to first answer, the baseline FT replaces): DeepSeek-R1 337.7 / 350.3 /
  490.1 s for EPLB none / offline / online; M3 triton 339.1 / 381.0 / 463.5 s (suite-draft.md:74-78). M3 msa relaunches
  slower: none 672.3 s (9270952), offline 589.7 s (9270953), online 702.7 s (9271166) vs triton 339.1, 381.0 and
  463.5 s (logs/m3-restart-9270952-summary.txt:58, logs/m3-restart-9270953-summary.txt:59,
  logs/m3-restart-9271166-summary.txt:57). The cause is not JIT: the relaunch reuses the caches (9270952). The
  extra time is a file-lock stall: every rank takes the MSA FMHA cache's `plan.lock` with `flock` before checking
  for a cached kernel (TRT-LLM's MSA patch, 3rdparty/patches/msa_minimax_m3.patch ~:9919), and the cache sits in
  `$HOME/.cache/minfer`, here NFS (`/root` is the user's NFS home in the container). Each hold takes milliseconds,
  but a waiting rank retries only on the NFS client's 30 s lock poll, so the 16 ranks wait 30, 60, 90 or 120 s; the
  other ranks then wait in the next collective. All 35 kernels were cached and none was rebuilt. A plain `srun`
  launch stalls the same (121.3 s); a node-local `MINFER_FMHA_CACHE_DIR` takes 0.2 s (job 9275238,
  logs/mpi-wireup-9275238/launches/07-S-r1). The stall hits four warmup phases (sampling_module_prewarm 121.2 s,
  attention_jit 123.5 s, general 123.8 s, cuda_graph_capture 88.3 s in 9270952's relaunch), and with a node-local
  cache main's none relaunch takes 219.2 s instead of 672.3 s (9278562 vs 9270952, n = 1 each). Main's code and a
  common cluster setup, not FT's ([Known limits](#17-known-limits)).

## 13. Acceptance criteria
- Healthy cost: the 2026-11-20 final benchmark plan in [User decisions](#user-decisions-fixed) (DeepSeek-R1 and M3
  DEP16, main vs FT on, 3 jobs per EPLB mode, reported as measured with its causes; results in
  [Healthy cost](#12-healthy-cost)). The n = 6 chain before it (main, FT off, FT on healthy, FT on recovered, on the
  same nodes) gives the FT off = main row: -0.06% [-0.92, +0.80]. Primary metrics (user, 2026-11-11): the standard serving benchmark's `output_throughput`, `median_ttft_ms`,
  `median_tpot_ms`, each as the mean paired difference with its 95% CI; TTFT/TPOT/ITL p99 and ITL p50 are reported
  with their CIs. Every measured cost is attributed (GPU vs host) and reduced where the design permits. Superseded
  bars: the 2026-11-11 Gate 1 (DEP32, >= 10 pinned pairs, < 1%) and the 2026-11-13 internal +-2% gate.
- Failure: throughput for the healthy, degraded and recovered phases is reported, with no pass/fail on a single
  window; pauses and startups are reported. Recovery targets: crash pause < 5 s, hang pause <= 65 s (60 s hang
  timeout + 5 s), admission pause < 3 s.
- Correctness, a hard gate: no failed or garbled requests beyond the documented `rank_failure` ones, rejoins succeed
  twice in a row, and the same model quality. Per phase (healthy, spanning the failure, N-K, spanning the
admission, rejoined), accuracy on a fixed eval subset (GSM8K if available offline, else MMLU) through the same server
must be within the healthy run's own noise; exact tokens are not required. Greedy probes are a smoke check; the
logprob margin at their first divergence tells noise from error.
  Greedy probe 9144811 (FT off, cf3888caa1, DeepSeek-V3-Lite ADP4, 4 arms, MTP on/off x block reuse on/off): every
  served request resolved to greedy sampling (TorchSampler or the one-model path), yet one request sent 10 times
  with nothing else in flight, on the same attention-DP rank each time, gave 1-10 distinct texts per prompt in every
  arm (registered verdict NOT_GREEDY). The variation comes from the forward pass, not the sampler or the rank that
  serves it, so exact-token comparisons are not a valid accuracy check here. Main's own code and build (e0875638c3,
  9145906, arms A and B) does the same: arm A gave 2, 6 and 7 distinct texts (registered verdict SAME_AS_MAIN).
- Correctness results:
  - DeepSeek-R1, suite job 9247238 (online EPLB, GSM8K 1319 questions, 18 passes per phase, 3 node-loss windows with
    operator rejoins, real MTP acceptance): PASS. Main 94.62%, FT healthy 94.68%, during failures 94.58%, after rejoin
    94.57%; lower bounds -0.24 pp (FT healthy vs main) and -0.39 / -0.39 pp (during failures, after rejoin, each vs FT
    healthy; 98.33% two-sided, Bonferroni over 3) against the -0.5 pp margin; requests in flight at the kills 179 of 192
    correct, 0 corrupt, 0 failed (logs/r1-correctness-9247238/correctness.txt:27; suite-draft.md:100-102).
  - DeepSeek-R1, older code fd43f0818d, 9197048: rejoined - healthy -0.234 pp, lower bound -0.578 pp, recorded FAIL at
    K = 12 (logs/final-9197048/r1-accuracy-readout.txt:19); the user ruled it within noise (2026-11-20 decision).
  - M3 (GSM8K decides, 2026-11-21): msa BF16 KV probe 9268881 90.220 / 90.447% vs triton 90.447 / 89.538% in the same
    job; FT crash and rejoin probe 9269542 90.220 / 89.538 / 90.978% across the phases, 0 BAD
    (logs/c33-perpr-builds.txt:446, :450). The msa sizing probe 9272403 measured p = 1.445 min per pass (max 1.468),
    B 90.599%, 0 BAD (logs/m3-gsm8k-probe-msa-bf16-9272403-summary.txt:41); the judged M3 correctness job follows
    from it by amendment 8am(5).

## 14. Requirements and rejected configurations
Startup rejects each with its reason (`check_fault_tolerance_requirements`). Owners: `check_llm_args`
(`tensorrt_llm/_wide_ep_fault_tolerance.py:65`) for the arguments; `check_supported` (`RFML:66`) before the model
builds; `prepare_model` (`RFML`) for the built model; MoE backend selection (`can_implement`: an unsupported backend
falls back to a supported one with one warning, and is an error only when pinned); `MnnvlDist.check_requirements`
for the platform. Every rejection other than the MoE backend fallback stays an error.

| Area | Required | Why |
|---|---|---|
| Parallelism | attention DP; no pipeline parallelism; EP over every rank; TP over every rank in `MnnvlDist`; no context parallelism | a failed rank takes only its requests and whole experts |
| Executor | overlap scheduler; KV cache manager V2; MPI executor (not Ray, RPC, `TLLM_DISABLE_MPI`) | only the overlap loop accepts or discards a step; only V2 defers reuse commits; membership comes with the MPI executor |
| Scheduling | chunked prefill, or `max_seq_len` <= `max_num_tokens` | a recomputed request is one context of prompt plus output |
| Decoding | no beam search; MTP with a fixed draft length (no `sa_config`, `draft_len_schedule`, `max_concurrency`, acceptance-rate gate) or none | recompute does not restore beams; ranks with different draft lengths run different numbers of MTP all-to-alls |
| EPLB | EPLB, `mode` standard (no per-layer dynamic), no `warmup_placement` | spare slots take a failed rank's experts; warmup placement runs MPI-world and NCCL collectives |
| Routing, KV | default ADP routing and admission (no KV-balanced admission, KV-aware routing, conversation affinity; attention-DP balancing, `enable_balance`, is allowed and the DeepSeek-R1 runs use it); no KV cache events; no KV connector; no KV compression; no `host_cache_bind_to_gpu_numa_node` | per-rank state a replacement lacks; events miss removals; a connector saves unaccepted steps; the resized pool would hold compressed pages |
| Other | no disaggregated serving; no `enable_lm_head_tp_in_adp`; no `torch_compile_config` (also no piecewise prefill graphs, no userbuffers); `modeling_v2` not `require`; no sleep mode; no `enable_return_routed_experts` | transfers do not follow membership; a failed rank takes its vocabulary share; userbuffers exchange handles over an MPI world of every rank; no v2 target meets the contract; sleep frees memory FT backs and unbacks; a discarded step would leave its routes |
| Model, MoE | an allowed architecture (`DeepseekV3ForCausalLM`, `Qwen3MoeForCausalLM`; `MiniMaxM3SparseForCausalLM` on the M3 test ref only); MoE backends per the contract; `NVLinkOneSided` fence path (`TRTLLM_NVLINK_ONE_SIDED_A2A_SYNC_PROTOCOL` not `sentinel`); all-to-all timeout >= 2 x hang timeout; `TLLM_FAULT_TOLERANCE_MODE` unset, no injected EP group health | only the fence path stops waiting on a failed rank; main's earlier mode would give the layers another EP group health |
| Sparse attention | no FT rule; M3's msa implementation with BF16 KV runs crash, rejoin and the pool resize under FT (9269542); an NVFP4 KV pool also resizes through `_resolve_pool_views` (code reading, logs/c33-perpr-builds.txt:440) | the KV shrink and grow and the recompute path are the same for sparse and dense attention |
| Platform | MNNVL with fabric handles; GDRCopy and CDMM for online EPLB; /dev/shm room; KV pool fits the largest failure's restore | late-write remap and host collectives use MNNVL memory |
| Launch | each rank its own process (not the server on every rank of an MPI job); no `torch.distributed` group at startup; secret and rendezvous exported; multi-node `mpirun --enable-recovery` on node 0's host; one supervisor per node; not several Slurm tasks | see [Launch](#8-launch-and-lifecycle) |
| Requests | n = 1, best_of = 1, no beam search | rejected per request (`LLM._check_arguments`) |

The fence path: `TRTLLM_NVLINK_ONE_SIDED_A2A_SYNC_PROTOCOL` selects `auto` (default), `fence` or `sentinel`
(`nvlink_one_sided.py:58-62`); under FT an `NVLinkOneSided` layer always runs the fence transport, also for `auto`
(`nvlink_one_sided.py:532-533`), and `sentinel` is rejected (`RFML:96-99`).

## 15. Design decisions and alternatives

| Decision | Alternatives, and why each lost |
|---|---|
| Every rank its own MPI world; startup over the store; per-step host collectives over MNNVL (`MnnvlDist`) | One MPI world: cannot admit a replacement (ULFM shrinks only). gloo per generation: no cancel of a pending op, no agreed outcome for the cut round, a TCP mesh per INSTALL. NCCL abort + rebuild: ~1.7 s per change and a slower per-step collective (probe); not pursued (user, 2026-11-13). Mooncake-style process group: timeout-based detection, an extra per-step collective, a 64-rank cap, unknown rejoin; follow-up only |
| Separate authority process started by rank 0 (fixed) | A thread in rank 0 shares its GIL (a GIL-starved rank looked hung). External store (etcd): a service per launcher, liveness as a lease. Restartable authority: a follow-up |
| Liveness by TCP connection; hang = end of a stalled wait-for chain for 60 s | A lease or a one-hop rule also excludes a hung rank's waiters; 5 s excluded a GIL-starved rank; 30 s left less margin for a slow host step |
| Late-write remap at the same addresses (MNNVL) | Per-sender rows: +7.5 GB or 0.16-0.22 ms per step (Phase 1). Recapture: time and memory at every change |
| Unbacked spare slots, not resident replicas (fixed) | Resident replicas would make failover a reroute but cost HBM while healthy (5.8-8.8 GB per GPU at DeepSeek-R1 DEP16, computed) |
| Ring host weights; restored experts placed off the node keeping their host weights; staged through the workspace after the remap | Full copies on every node: 366 GiB /dev/shm per node at DeepSeek-R1 DEP32 and a longer startup. Host fabric memory dies with the exporting processes in a node loss |
| Restore planned from each active rank's own slots after the last EPLB abandon; digest + row bytes allgather before any write | The lowest survivor's view of others: can differ after an interrupted EPLB update or restore. Slots at READY: a rank may run one more EPLB iteration after READY |
| Startup replay by call index behind `Distributed` | Start alone plus named agreements: leaves ~20 unguarded warmup and capture gathers and KV reductions as silent divergence. A typed deployment snapshot: the same per-site risk |
| Change runs inside the interrupted host round | Unwinding to a common round needs a per-round acknowledgement on the healthy path |
| Admission at a step boundary, no abort; EPLB plan restarts at resume | Aborting steps on admission made ranks end EPLB iterations at different points (online-EPLB accuracy collapse) |
| One phase enum and transition table per rank | Five flags left states to inference |
| Native host wait, one GIL release per round; bounded spin | A Python poll loop put other threads' bursts on the critical path; holding the GIL cannot overlap a burst; `sys.setswitchinterval` changes every thread; broadcasts returning after the send break "one round apart"; an unbounded spin burns a core on a failed rank |
| One send slot copied to every row (source pitch 0) | One filled slot per peer: N copies in pinned memory (4.19 MB vs 131 KB per rank for a 64 KiB broadcast at N = 32) |
| Signed store values, hello token, trusted network | Unsigned values: a process that reaches the port could make a rank unpickle its value. A key namespace turns a loud refusal into a silent hang. TLS: later, for an untrusted network |
| Memory release measured and retried once a second | A "process ended" event does not exist for IMEX releases; returning rows only at the next change keeps a given-up deployment short for good |
| Preemption loop in the restore shrink; restore-fit check at startup | C++ alone knows whether pages fit; the same oracle at startup fails early instead of ABORTED at INSTALL |
| Online EPLB on main's CPU update path; spare slots via GDRCopy | GPU copies for spare slots deadlocked a replacement (driver lock under EPLB's GPU stage wait) |
| FT-on tuner keys equal main's: the autotuner gets only the active slots' weights (Cutlass `torch_custom_ops.py:313-319` at 37ad677020, 305a24a4df; CuteDSL NVFP4 67f2d8e0cb, 326bf67fa6; tests in `test_moe_backend.py`) | Full slot shapes plus the active count in the key: FT on never reused main's tuning cache or pinned tactics |
| Auto rank restart, manual node restart (`--rejoin-node`) | Automatic node relaunch through PRRTE's `prun`: a new PMIx namespace, refused as root by default, exit 0 whatever the status, coupled to PRRTE internals |
| Ending a failed job: SIGTERM to `mpirun` | `pterm` exits 0; `PMIx_Abort` under `--enable-recovery` ends nothing |
| `active_only` as an explicit keyword | A gather keeps rank indexing; a vote that must skip failed ranks says so at the call |
| Why not torch elastic, Ray, `ncclCommShrink`? | torch elastic restarts the whole local worker group. Ray restarts an actor but still needs the remap, membership and rejoin (Ray and RPC are rejected at startup). `ncclCommShrink` drops ranks but admits no replacement without a rebuild, and per-step collectives here must stop mid-wait |

## 16. Invariants
A change must keep all of these (developer guide, Invariants):
1. FT off keeps main's behavior except the listed changes ([FT off = main](#11-ft-off--main-and-mains-earlier-ft-mode)).
2. The authority is the only source of membership; a rank never removes a peer on its own.
3. Never consume an incomplete round: a step whose all-to-all an abort cut short is not accepted; its outputs are
   rewound and its requests recompute; a discarded step stores no reusable pages.
4. No write from a former member reaches memory a survivor reads (all-to-all workspaces and host collectives).
5. Every rank resumes from the same state: one resume iteration and epoch; one placement plan from one gathered input.
6. CUDA graph addresses never change: masks, abort state and remapped memory are edited in place.
7. Host collectives respect the active rank mask in one place (`Distributed`); every host collective used under FT is
   overridden in `MnnvlDist`.
8. A replacement reaches the original ranks' startup results: every startup host collective goes through
   `Distributed` and the startup record; per-process payloads are marked `rank_varying`.
9. Memory is borrowed, not ratcheted.
10. Hang bound: exclusion at about the hang timeout plus one report interval; kernel timeout >= 2 x hang timeout.
11. Every new step in a shared path has a "nothing to do" fast path and a feature-off test.

Checked against the code at 86ecd3670f (2026-11-24, code reading; assumption: a sender's batched copy has fully
landed by the next change, true for process failures):
- Invariants 4-5, late writes before the remap: an evicted rank that wakes can still write to rows survivors map
  until INSTALL's remap, but the only peer read before it is the interrupted round N-2 over active peers
  (`mnnvl_host_exchange.py:368-372, 390-404`); the evicted rank cannot stamp a later epoch (it never installs,
  `rank_failure_recovery.py:532-533`, and cannot finish N-1, `host_exchange.py:243-247`), packets of another epoch
  are rejected (`mnnvl_host_exchange.py:398-401, 407-423`), and every survivor takes N-2 from the row of the survivor
  that finished it, so all agree.
- Invariant 5, a retried change that evicts that survivor: the resume epoch comes from the remaining survivors
  (`authority.py:359-368, 380-383`); each takes N-2 from its kept copy or a remaining peer's row
  (`host_exchange.py:221-238`, `mnnvl_host_exchange.py:367-372`), identical because one batched copy writes the same
  bytes to every row (`hostExchange.cpp:98-133`).

## 17. Known limits
- Node 0 is the whole control plane: losing rank 0, node 0 or the authority, or an authority stall over 28.5 s (always
  at 30 s), ends the deployment. A restartable authority (node 0's supervisor restarts it on the same store port; it
  rebuilds from the ranks' re-hellos) costs ~250-300 product lines: client reconnect and re-hello, a reconnecting
  store client (torch's TCPStore client does not reconnect), every in-flight `StoreGroup` exchange lost with the store,
  a deadline for ranks that never re-hello.
- After a node loss the deployment serves at N-K, its ranks given up, until the operator returns the node.
- A second failure before the replacement rejoins is recovered only if the remaining spare slots hold every expert,
  the survivors' KV cache can lend the memory, and (static EPLB) the lost experts' ring copy survives: after node X's
  loss, a rank lost on node X+1 ends in ABORTED (`test_deepseek_r1_node_then_rank`); a second node loss ends in
  ABORTED on coverage unless EPLB replicas cover it.
- A rank that keeps failing after serving 600 s each time is replaced again and again; no failure budget over a
  window stops it; `rank_restarts_total` shows the rate.
- Host work inside a step counts toward the hang timeout (grammar compile for a new guide, user logits processors are
  not bounded); on rank 0 a false hang ends the deployment.
- KV v2 regions with a fixed slot count are not shrinkable; DeepseekV3 declares none; a model that does must take them
  out of the restore headroom.
- A rank process that survives SIGKILL for 600 s (stuck in a driver call) gives its rank up until the job restarts.
- Host-weight leak: only a supervisor's own stop or signal handler unlinks its node's host weights
  (`_unlink_host_weights`). After a SIGKILL of the supervisor, or a lost node that is not returned, they stay in
  `/dev/shm/<TRTLLM_EPLB_SHM_NAME or moe_shared>_*` until removed by hand or until the container or pod ends (with the
  host's /dev/shm on Slurm, an epilog must remove them); startup lists the same user's leftovers when /dev/shm is too
  small.
- With more than 32 ranks, two hung ranks 32 apart are excluded one hang timeout apart, since a kernel lane names
  only the peer it currently waits on ([Hang rule](#hang-rule)).
- A rank or node supervisor that reads nothing while more than 4 MiB wait to be sent to it is disconnected (counted
  as failed); no test covers this.
- An owed workspace row is not counted by the restore's KV sizing; a second failure before it frees can fail that
  rank's install, which ends the process and fails over.
- Under FT the KV reuse commit lands one step later while healthy ([Failover](#6-failover-to-n-k)).
- A failed rank's request that already streamed continues as prompt plus streamed tokens only if it is a streaming
  single-sequence request without beam search, guided decoding, logits processors, prompt logprobs, logits or
  additional outputs, multimodal or disaggregated inputs (`can_continue`, `rank_failure_requests.py`, H-follow-ups);
  any other fails (503 `rank_failure`).
- Penalties and `min_tokens` after any recompute (main's KV-pressure preemption too) measure from
  `py_orig_prompt_len`, which then covers prompt plus output: a main bug, its own follow-up PR.
- Every host round is a header barrier; each poll is a device-to-host copy plus a stream sync (~5-9 us, estimated).
- The request burst over MNNVL host collectives grows with N (35.1 vs 14.5 ms MPI at 8 ranks, 62.6 vs 21.0 ms at 32).
- Control plane at 72+ ranks: each rank reports every 0.5 s (144 lines/s at 72 ranks); a waiting `StoreGroup` gather
  polls the store (`wait_for_keys`, about 4N requests/s at N <= 63) and moves N^2 values; proven up to DEP32.
- CI covers one node (4 GPUs: crash, crash-hang and a rejoin per target in `l0_gb200_multi_gpus.yml`); several nodes
  and a whole-node loss run outside CI.
- Not covered on DeepSeek-R1: the restore's preemption loop (unit test `test_full_kv_pool_preempts_newest_requests`
  only; the restore log reports requests preempted per rank). A hang at the 60 s default is covered: 9 DeepSeek-R1 and
  9 M3 hang cycles in the suite, kill->commit 62.1-63.3 s and 60.9-61.8 s (suite-draft.md:50).
- Recompute after a loss: every request of the aborted step is re-prefilled on each survivor, about 2-5 s on
  DeepSeek-R1 and 37-69 s on M3 triton (suite-draft.md:53), during which decode slows. Rolling back only the aborted
  step is in [Later](#18-later).
- M3 after a loss (triton implementation, superseded by msa): 71-86% of proportional after a crash, 43-63% after a
  hang, 48-71% after a node loss (readout-batch-9257245; suite-draft.md:49-51). Decode alone is near proportional
  (90-98%); the gap is fragmented, imbalanced prefill steps, since M3's config has no attention-DP context batching
  (logs/c33-perpr-builds.txt:429, :431). Not measured: a healthy M3 under the same desynchronized arrivals. The M3
  msa suite measures it again.
- M3 rejoin pause: 3 of 9 node rejoins took 3.11-6.50 s on the triton implementation because READY waits for a long
  prefill step in flight ([Serving](#10-serving-health-and-metrics)); the M3 msa suite updates it.
- Attention-DP balancing (`enable_balance`, main's): with `timeout_iters` 60 it holds context requests until ranks
  align, which idles slots once request completions spread out; with real MTP acceptance main's DeepSeek-R1 serves
  47.4k tok/s at 32/GPU vs 53.3k with forced acceptance, about 2.9 points of the 12.3% from acceptance and the rest
  from these idle slots (9269143; suite-draft.md:144-151; `py_executor.py:1129-1148` at e0875638c3). Main's
  behavior, the same in both arms; main's own switch `TLLM_ADP_BALANCE_MIN_GENERATION_REQUESTS` shortens the wait.
- A replacement's weight load takes ~300 s while the serving ranks of its node run (online EPLB, P1 9219897; static
  234-253 s in 9198003 and 9200252) vs 61-101 s without them (older code; open-items.md:252-254). The contended
  resource is not identified; a lone replacement also prefetches only its node-rank share of the checkpoint
  (open-items.md:187-193). Both are in [Later](#18-later).
- M3 msa startup is slow in main: the msa indexer prewarm stalls up to ~121 s on the `minfer` FMHA cache lock over
  an NFS home, not JIT and not MPI (job 9275238; [Healthy cost](#12-healthy-cost)); a node-local
  `MINFER_FMHA_CACHE_DIR` removes it. A main relaunch takes 589.7 s vs 381.0 s on triton
  (offline, 9270953 vs 9254586), 672.3 s vs 339.1 s (none, 9270952 vs 9254500) and 702.7 s vs 463.5 s (online,
  9271166 vs 9254515). Whether an FT replacement, which starts as its own one-process MPI world, hits the same stall
  is not measured yet.
- Online EPLB shutdown (older code 062c975417, P1 9219897): at each case's end one rank per node on nodes 1-3 did not
  exit within 10 s and was killed; the static-EPLB runs ended cleanly and the lifecycle verdict passed; cause not
  explained (open-items.md:249-251).
- Online-EPLB timing: no GPU test times a removal against an online-EPLB update. The plan input after the last
  abandon has a unit test (`test_restore_plans_from_slots_after_abandon`); the online e2e
  (`test_rejoin_on_target[bf16_online_eplb]`) kills at a random time and judges the weights only through accuracy.
- One NVLink domain; beyond it needs an RDMA all-to-all that revokes memory keys and a network host transport behind
  `HostExchangeGroup`. Kubernetes is not supported. Hardware loss and scope B end the deployment.

## 18. Later
- Sentinel transport under FT (next step): closes a 5.65 us per call gap to main's default (estimated up to ~0.66 ms
  per DeepSeek-R1 step, RESULTS.md:305).
- Dispatch-side a2a fix, candidate a (mask in registers): first a confirmation run at a larger n stated in advance,
  same rules; measured gain 0.648 us per dispatch call, combine +0.364 us (9116386).
- Roll back only the aborted step instead of recomputing every request in it (keep survivors' KV for requests whose
  layers did not change); an optional optimization: it saves the 2-5 s (DeepSeek-R1) and 3.0-5.6 s (M3 msa)
  re-prefill (2026-11-23 decision).
- Judged failover design: alternate the crash/hang/node cycle order, or add a no-loss baseline with out-of-phase
  requests. In the M3 suite crash is always cycle 0 with all requests in phase, which batches its prefills, so hang
  and node windows read lower than crash (review/round-8/m3-msa-failover-analysis.md).
- Replacement start: prefetch the whole checkpoint in a lone replacement (233-253 s weight load vs 59-86 s, draft
  review/round-8/replacement-load/prefetch-whole-checkpoint.diff); find the resource a busy node contends for (~300 s
  weight population).
- A bounded wait for workspace rows an excluded process still holds before a restore, inside the install deadline
  (open-items.md:244-248).
- A test for the 4 MiB unsent-bytes disconnect.
- The per-step incomplete-round check captured in the decode CUDA graph, which removes its ~14 us of host time per
  step.
- Host collectives: K slot sets (epoch mod K) so a round waits only on the headers of round epoch-(K-1), removing the
  header barrier; a receive row the CPU reads directly (the own MNNVL row through GDRCopy), so a poll is a CPU load; a
  pull layout for the request burst.
- Tests: a multi-GPU test that compares each active slot with its expert's host weights after COMMITTED under online
  EPLB; a multi-node CI stage.
- Main: the online-EPLB host-weight build speed-up (each launch copies ~366 GiB at ~2.2 GiB/s, ~150 s,
  suite-draft.md:108) and the per-layer `gc.collect()` (~50 s per rank of DeepSeek-R1 load) as separate main PRs;
  restore from a peer GPU's resident replica where one exists; the curated M3 config on msa
  (`examples/configs/curated/minimax-m3-throughput.yaml`) and an issue on attention-DP balancing's idle slots, if the
  user agrees.
- Node and launcher: scope B; a launcher adapter for PRRTE; Kubernetes (a launcher check and an e2e); a clean drain on
  SIGTERM to `mpirun`; replacement on another GPU in the same rack (segments are mapped by handle, so the design
  allows it).
- Control plane: a restartable authority; waits without store polling; control endpoints (exclude a rank, cancel a
  replacement); KV-router removal events.
- Memory: event-based release; online EPLB with home + buddy host weights or filling them from GPUs over NVLink.
- Serving features, each through an existing seam: disaggregated serving (the cache transceiver registers a
  replacement's agent, the context side retries transfers, the router weights instances by active ranks); KV-aware
  routing (`ADPRouter` re-derives per-rank state); KV events; KV connector (save after acceptance); KV compression;
  other drafters (acceptance rolls back drafter state); beam search, n > 1 (recompute restores beams); the non-overlap
  loop (calls `accept_step`); sleep mode.
- Backends: TRTLLM-Gen, DeepGEMM (FP8 DeepSeek-R1), DeepEP, MegaMoE through the contract. Not planned: Staircase (the contract
  leaves room for it).

## 19. PR plan
The PR plan (fix PRs F1-F11, then PR R1, PR R2, ...) is in `results/RESULTS.md`, section "PR plan".

## 20. Evidence
Code column: the ref a job ran (older refs ran the same design unless noted). Full tables, methods and sources:
`results/DATA.md`.

| Claim | Jobs (code) | Result |
|---|---|---|
| Healthy cost, final suite, DeepSeek-R1 DEP16 | 9 judged jobs, readout 9254316 (4779f0509f) | FT on vs main tok/s, n = 3 per cell: none -1.33 / -1.65, offline -0.75 / -2.53, online -0.53 / -1.37 % at 32 / 128 per GPU (aggregate.txt:300-323); 0 dropped pairs, fence and forced-MTP gates 18/18 |
| Healthy cost, final suite, M3 triton DEP16 | 9 judged jobs, readout 9257245 (4adb058bd8) | none -0.28 / -0.06, offline -0.14 / -0.09, online +0.39 / +0.17 % (aggregate.txt:300-323); superseded for M3 by msa (8am(6)) |
| Failover and rejoin, final suite | readouts 9254316, 9257245 | 27 cycles per model; kill->commit and N-K per [Serving](#10-serving-health-and-metrics) and [Known limits](#17-known-limits) (aggregate.txt:668-696) |
| Pooled chain, FT off / on vs main, DeepSeek-R1 DEP16 | 9196650, 9198670, 9201390, 9201312, 9204820, 9206115 (fd43f0818d) | FT off vs main -0.06% [-0.92, +0.80]; FT on vs off -1.13% [-2.29, +0.03], decode step +0.88% [+0.82, +0.95], n = 6 (logs/c33-perpr-builds.txt:242) |
| C2 probe, run-to-run | 9205423 (fd43f0818d) | FT on vs off -0.95% (pairs -1.36, -0.55); slow-step bursts move between arms (logs/c33-perpr-builds.txt:227) |
| Real vs forced MTP acceptance, DeepSeek-R1 (preliminary, n = 1) | 9269143 unforced, 9249520 forced (4779f0509f) | main 47.4k / 75.9k vs 53.3k / 79.3k tok/s at 32 / 128 per GPU; FT on vs main -2.3% / -1.7% unforced (logs/r1-unforced-9269143-summary.txt:37-40; suite-draft.md:144-151) |
| Correctness, DeepSeek-R1 | 9247238 (4779f0509f) | GSM8K non-inferiority PASS in every phase (logs/r1-correctness-9247238/correctness.txt:27) |
| Accuracy NI, DeepSeek-R1 (older code) | 9197048 (fd43f0818d) | rejoined lower bound -0.578 pp vs -0.5, recorded FAIL; ruled within noise (logs/final-9197048/r1-accuracy-readout.txt:19) |
| M3 on msa, BF16 KV | 9268881; 9269540; 9269542 (4adb058bd8) | 6.25x triton's tok/s (30506 vs 4880), prefill step median 0.35x, GSM8K 90.220 / 90.447 vs 90.447 / 89.538; NVFP4 KV variant 31169 tok/s; FT crash commit +0.7 s, replacement active, P1-P3 GSM8K 90.220 / 89.538 / 90.978, 0 BAD (logs/c33-perpr-builds.txt:446-450) |
| Main restart, warm page cache | 9253269, 9253436, 9253433; 9254500, 9254586, 9254515; msa 9270952, 9270953, 9271166 | DeepSeek-R1 337.7 / 350.3 / 490.1 s; M3 triton 339.1 / 381.0 / 463.5 s; M3 msa none 672.3 s, offline 589.7 s, online 702.7 s (suite-draft.md:74-78; logs/m3-restart-9270952-summary.txt:58, logs/m3-restart-9270953-summary.txt:59, logs/m3-restart-9271166-summary.txt:57) |
| Open-loop timeline, DeepSeek-R1 | 9258478 (4779f0509f) | 7/7 windows valid; crash lowest bin 35%, then 99.0%; node lowest 1.4%, then 98.7% (suite-draft.md:88-90) |
| FT off vs main, DeepSeek-R1 DEP16 (older code) | 9050398-9050400 | output tok/s -0.01% [-1.19, +1.17], 6 pairs |
| FT on vs FT off, DeepSeek-R1 DEP16 (older code) | 9059033-9059035 (fa51bbe05e) | tok/s -2.98% [-3.66, -2.30]; decode step +0.95% [+0.92, +0.99] |
| Node loss, DeepSeek-R1 DEP16 (older code) | 9043733, 9059728, 9061975, 9045756, 9045757 | serving again 4.59 s [4.06, 5.12]; tok/s while degraded -9.0%; after the operator's node return +0.54%; back at 16 GPUs 237 s after release |
| One-GPU loss, DeepSeek-R1 DEP16 (older code) | 9043734, 9059045 | serving again 1.99 / 2.47 s; tok/s -2.9% |
| Main warm restart, DeepSeek-R1 DEP16 (older main 44721e68d5) | 9062031 | 212.0 s to first token; stale, see the restart row above (suite-draft.md:120-122) |
| Online EPLB, DeepSeek-R1 DEP16 (preliminary, older code) | 9060719, 9060721, 9065280, 9065281; 9061430, 9063888 | decode step +1.13% (n = 2, logs/oe-readout-summary.txt); node loss tok/s at N-K -9.71% [-12.44, -6.98] against the warm runs before (without before.0), -4.39% [-29.37, +20.58] against all runs before; n = 1 (results/figures/tables.md:216, logs/recovery-client-oe-b-9061430.txt). The final suite's online rows replace it |
| Single-frontend gap, DeepSeek-R1 DEP32 (older code) | 8893651; V3-Lite DEP4 8898873 | FT on -57% vs FT off with one frontend; not reproduced on V3-Lite (FT on -2.5% with one frontend; FT off +6.9% with eight); closed by 9273305 (8an): R1 DEP16 one frontend, decode step +2.05% [1.90, 2.20], throughput +6.5% n=3 pairs CI [-24.7, +37.7], frontend-bound; -57% does not reproduce |
| a2a mask/abort decode cost | 9090111 | +0.995 us per call [+0.778, +1.467]; spare slots +0.027 us |
| Incomplete-round load hoisted in prepare-combine and sanitize, dependent launch triggered before the combine check | 9096316 | saving 0.156 us [-0.043, +0.336] per call, below the rule (<= 0.5 x cost); not in the code |
| Host-exchange late wake, spin fix | 9090780; 9095022 | +0.770 ms late vs MPI; 150 ms spin +0.002 ms; wait tests fail before, pass after |
| Fence vs sentinel | 9095907 (e671a0dbc2) | BF16 combine (the R1 runs) decode +5.65 us per call; low-precision combine both on fence |
| FT-off a2a SASS = main | 9093690 (8b20cca302) | all judged FT-off instantiations identical |
| Stack e2e, units (older code) | 9093683, 9093689 (8b20cca302) | crash + rejoin PASS; only main's known unit failures |
| Final code (9e535f9087) (older code) | - | no build or run result read for this document; 6ab980abda build 9111117 had no result line |
| DeepSeek-R1 NVFP4 DEP32 crash, hang (older code) | 8887375 (candidate3) | pauses 1.603 s / 30.676 s (30 s timeout), admissions ~1.0 s, GSM8K no phase loss, survivors 78 -> 78 graphs |
| V3-Lite DEP8 node loss; two ranks on two nodes | 8903431 (c6-w4e) | node pause 3.9 s; two ranks removed and rejoined in one change each |
| V3-Lite NVFP4 CuteDSL crash | 8915921 (c6-w4o) | pause 1.845 s, admission 1.982 s, no accuracy loss |
| V3-Lite online EPLB crash and rejoin | 8948479 (74407ef7fc) | pause 2.838 s, admission 1.018 s, no accuracy loss |
| Online-EPLB collapse after rejoin, and its fix | 8850758, 8853542; 8871583, 8878578 | collapse when admission aborted steps; none after the step-boundary admission and plan restart |
| Online-EPLB replacement deadlock | 8812485, 8814629, 8825948, 8847234; 8829268 | GPU copies for spare slots; GDRCopy-pinned VMM slots work |
| Restore-fit check | 8843771 | DeepSeek-R1 NVFP4 DEP4 rejected, 19.5 GB short |
| Memory release retry | 8918474 (c7-r6) | 295698432 B short at release, full 2 s later |
| KV v2 resize | 8853034 | live pages and page tables byte-equal through shrink and grow |
| Recompute on main's stack; isolated startup | 8781614; 8789519 | interrupted step recomputed; a rank started alone in 108 s |
| Measured capacity in replay | 8880075 | a measured input may differ: the replay checks that the replacement's own capacity covers the recorded one |
| Host collectives vs MPI | 8833957, 8839010 | p50 per decode step 517 vs 1311 us (2x4), 941 vs 2544 us (8x4); burst 62.6 vs 21.0 ms |
| NCCL abort/rebuild probe | 8993899 | ~1.7 s per change; per-step 206 us vs MPI 92.5 us vs `MnnvlDist` ~71 us |
| MPI cannot admit | 8626892; 8627593, 8628024; 8664588, 8665111, 8682763 | ULFM shrinks; respawn and connect/accept fail |
| Full host-weight copies | 8922226, 8911124 | 366.3 GiB vs 2.7 GiB /dev/shm; weight population 122-143 s vs 27 s |
| Page-locking host weights | 8796345 | no gain on GB200 |
| Store wait and the GIL | 8919361 | longest Python stall 0.0103 s in a 9.63 s wait |
| Post-failover survivor stall (open) | 9389981 (main); 9403567; 9404297 A/B; REG 9403607 R1.B.0 | DeepSeek-R1 DEP16, ~90 s after a node loss: every survivor's executor thread in `cudaEventSynchronize`, every survivor GPU 100% util, 0% mem util, ~215 W (inferred: a comm kernel waiting on a peer flag); with online EPLB and with EPLB off, with the KV cap and (block reuse) without; the hang detector contains it (rank removed, < 1 s restore); kernel name not captured (cuda-gdb lacked the container's mount namespace; attaching froze the rank and skews which rank is reported) |
| Launcher | 8806391; 8801883; 8870716, 8879087, 8871551; 8963903 | scope A holds; Slurm PMIx cancels the step; SIGTERM to prterun ends the job (rc 1, 6 s); mpirun kills supervisors in ~0.45 s |

## 21. Terms
Names follow main's term, then the project's, then the standard one.
- Active rank mask: the members of the current generation (`active_mask`; main's `EPGroupHealth.is_active`, the
  kernels' `active_rank_mask`). Active slots: the slots the load balancer routes to.
- Authority: the CPU-only process, started by rank 0, that decides membership and hosts the rendezvous store
  (`Authority` in `M/authority.py`, the decisions without I/O; `AuthorityProcess` in `M/authority_process.py`, the
  server). The user decision's "RISE coordinator"; "coordinator" clashes with main's.
- Abort state (`MoeA2AAbortState`; `MoeExecutionState.abort`): pinned host words the all-to-all kernels poll inside
  waits. Incomplete round: an all-to-all round an abort cut short; its outputs are never consumed. Incomplete-round
  word: a uint32 per rank's workspace, set on such a round; while nonzero the rank's collectives exchange with itself
  only. Rearm: clearing it at INSTALL.
- Epoch: the host-collective round counter in the resume state, from which backends derive their counters.
  Generation: the membership's version, incremented by every PROPOSE.
- Expert coverage: every expert of a failed rank has a free spare slot on an active rank and a live copy (host or
  GPU) to restore from.
- Failed rank: its process is gone, or the authority excluded it. Hung rank: the end of a wait-for chain with no
  progress for the hang timeout. Given up: a rank no replacement is coming for.
- Fence path: the `NVLinkOneSided` synchronization that honors the active rank mask and the abort state, as opposed
  to the sentinel transport.
- Forward vote: the attention-DP vote before each forward; under FT `RankFailureRecovery.forward_vote`.
- Forced MTP acceptance: `TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=1`, TRT-LLM's perf-sanity setting; it overwrites
  the accepted count after real verification, so step times match and throughput is higher than with real acceptance.
- Fresh pages: new physical memory a remap maps for a row a former member may still write (`rows_needing_fresh_pages`).
- Hang timeout (`HANG_TIMEOUT_S`, 60 s). Stall start: when the no-progress time began; a hang's detected time.
- Hello: the first line on a liveness connection (token, rank, replacement flag).
- Host collectives over MNNVL memory: `MnnvlDist` behind `Distributed`, on `HostExchange` and its transport
  `HostExchangeGroup` (`MnnvlHostExchangeGroup` over `HostExchangeMnnvlMemory` rows).
- Host weights: per-node host copies of expert weights in /dev/shm (main's `HostMoeTensorSharer`;
  `DeploymentHostWeights`). Ring host weights: each node keeps the next node's experts. Staging: copying an expert
  from another node's host weights into a target's spare slot through the all-to-all workspace. Reattach: a
  replacement maps the host weights its rank wrote.
- Incarnation: 0 for a rank's original process, n for its n-th replacement.
- Late-write remap: remapping peer-writable MNNVL memory among the active ranks at the same virtual addresses with
  fresh pages (`MembershipWorkspace`, `MembershipMnnvlMemory`), so a former member's late writes land where nobody reads.
- Liveness connection: a rank's or node supervisor's TCP connection to the authority. T_dead: `DEAD_TIMEOUT_S`.
- Membership client (`MembershipClient`): the per-rank thread that keeps the liveness connection, sends reports and
  applies records ("agent" means a NIXL agent in main).
- Membership phase (`_Phase`): SERVING, STOPPED, INSTALLING, RESUMING, JOINING. Resume iteration: the survivors'
  largest paused iteration; the install finishes at the top of the next.
- Membership record / rank report: what the authority publishes / what a rank sends up (progress, idleness, waits,
  reply, where it paused, `joining_ready`).
- Node supervisor: the per-node process that starts the node's ranks and replaces a failed one. Node view / node
  report: what the authority tells a supervisor / what it reports (its given-up ranks).
- msa, triton: two of main's sparse-attention implementations for MiniMax M3 (`sparse/minimax_m3`); msa is the one
  the model's guide recommends, triton the one main's curated M3 config uses.
- Plan digest: the digest of a rank's restore plan (staging included), compared with the lowest active rank's.
- Proportional: throughput after losing K of N ranks as the healthy value x (N-K)/N; a reference, not a bound, since
  the closed-loop load per GPU rises after a loss.
- Release: returning empty spare slots and owed workspace rows to the KV pool after a committed change.
- Rendezvous store (main's term): the authority's `TCPStore`, through `SignedStore`. `StoreGroup`: a communicator over
  it whose exchanges reach only its active members (startup group, INSTALL gathers, remap). `StoreComm`: main's store
  collective shared by `StoreDwdpGroup` and `StoreGroup`.
- Replacement: a new process for a failed rank, on the same GPU in the same job. Joining rank: a replacement during
  its admission (rejoin). Survivors: active ranks that were members before the change.
- Shared secret (`TLLM_FAULT_TOLERANCE_SHARED_SECRET`): the per-deployment key behind the store tags, the hello token
  and the host-weight names.
- Spare slots: extra EPLB slots per rank, unbacked while healthy, backed when a failed rank's expert is restored.
- Startup record (`StartupRecord`, `Distributed.startup_record`): rank 0's record of the startup host collectives,
  with the fingerprint. Starting alone: a replacement starting with membership {itself}. `REPLACEMENT_CANNOT_START`
  (78): its exit status when it cannot start; it is not restarted then.
- Waited flags (`waited_flag`): per peer, the round flag a long all-to-all wait waits for, published in the abort
  state; a kernel lane names only the peer it currently waits on.
