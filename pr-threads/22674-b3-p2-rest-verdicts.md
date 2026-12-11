SUMMARY: 26 threads: REAL 0, HANDLED 6, KEPT 20 (head fb8018a8e2; all P2, all "speculative"/"plausible_hardening")

Method: read each cited symbol at the head (`git show fb8018a8e2:<path>`), traced callers and invariants. Line numbers below are file lines at the head.
Stacking: `git log 102cac8c16..fb8018a8e2 -- <path>` shows #22674 itself changed `virtualMemory.h`, `moeAlltoAllOp.cpp`,
`cute_dsl_custom_ops.py`, `cpp_custom_ops.py`, `torch_custom_ops.py`, `communication_factory.py`, `eplb_expert_restore.py`,
`rank_failure_model_load.py`, `llm_args.py`, `unbackedSlotMemory.h`. `moeAlltoAllKernels.cu` and `nvlink_one_sided.py`
have no commit in that range: their code comes from #22600 (33ac8e3770, 93aceb421d, f854b29102, d8b8e2f9ac). Those threads say so.

Duplicate groups (same root, one verdict):
- G1 (incomplete-round word read during a kernel): threads 8 (and the "different blocks" part of 3).
- G2 (fakes of the unbacked-slot ops): threads 11, 12.
- G3 (tuner_num_local_experts unvalidated): threads 13, 18.
- G4 (rank-mask validation moved device-side): thread 5 (and the "offset without abort" part).
Thread numbering below is the order in `22674-b3-p2-rest.json` (0-based index in brackets).

---------------------------------------------------------------------------------------------------------

## [0] PRRT_kwDOKH5No86_BjyL
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270564
- path:line: cpp/include/tensorrt_llm/runtime/virtualMemory.h:276
- verdict: KEPT, confidence: high
- stacking: written by #22674 (3489989c50 "Unmap the range when cuMemSetAccess fails in UnicastConfigurator::setup"); before it, nothing was undone.
- evidence: virtualMemory.h:264-284 (`setup` unmaps in a catch handler and logs a failed `cuMemUnmap` on purpose so the `cuMemSetAccess` error is the one that propagates; the comment at 270-273 says so). `CUDAVirtualMemoryChunk::materialize` (virtualMemory.cpp:50-58) does not call `teardown` for a failed `setup`, so this is the only unmap. A failed `cuMemUnmap` on a range that was just mapped is a sticky CUDA context error; `teardown` itself (line 289) would fail the same way. No retry path can recover it.
- reply draft: Kept: a `cuMemUnmap` that fails right after a successful `cuMemMap` means the CUDA context is already broken, so the rollback logs it and lets the original `cuMemSetAccess` error propagate instead of masking it.

## [1] PRRT_kwDOKH5No86_Bjyb
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270584
- path:line: cpp/tensorrt_llm/kernels/moe/communication/moeAlltoAllKernels.cu:299
- verdict: KEPT, confidence: medium
- stacking: from #22600 (file unchanged in 102cac8c16..fb8018a8e2).
- evidence: `record_cancelled` (299-302) stores a status word that the host reads after the forward (`MoeExecutionState.aborted`, execution_state.py:144-146, called after the stream event). The word publishes no payload, so no release ordering is owed; the kernel exit orders the store before the host's read. Its two callers run after an `ld.relaxed.sys` of `abort->requested` (369) or of the incomplete-round word behind `fence.sc.sys` (1573-1580), both `asm volatile`, so the compiler cannot move the store above them, and the hardware keeps the order inside one thread. `publish_waited_flag` has a "memory" clobber because the host polls it while the kernel runs; the status word is not polled mid-kernel.
- reply draft: Kept: the cancelled flag carries no payload and the host reads it only after the forward's stream event, and the store follows the `asm volatile` loads that decide it, so no extra clobber or release is needed.

## [2] PRRT_kwDOKH5No86_Bjyf
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270593
- path:line: cpp/tensorrt_llm/kernels/moe/communication/moeAlltoAllKernels.cu:394
- verdict: KEPT, confidence: high
- stacking: from #22600.
- evidence: moeAlltoAllKernels.cu:375-377 documents it ("With HONOR_ABORT it ends after kAbortPollCycles"). The timeout reaches the kernel only through `moeA2ASetTimeoutOp` in whole seconds, 1..86400 s, or the 300 s default (moeAlltoAllOp.cpp:55-62), i.e. at least 2e9 cycles at kAssumedClockHz. kAbortPollCycles is 1e5 cycles (50 µs). No launch can carry a budget below the first phase. The two kernel families differ by design (HONOR_ABORT = ENABLE_RANK_MASK).
- reply draft: Kept: the budget is set in whole seconds (at least 2e9 cycles, `moeAlltoAllOp.cpp:55-62`), so the 1e5-cycle first phase of the abort-aware wait can never exceed it.

## [3] PRRT_kwDOKH5No86_Bjxa
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270495
- path:line: cpp/tensorrt_llm/kernels/moe/communication/moeAlltoAllKernels.cu:838
- verdict: HANDLED, confidence: medium
- stacking: from #22600.
- evidence: (a) Lanes cannot disagree about an unconfirmed peer. A lane's wait ends only when its peer arrives or the abort request is seen (wait_round_flag 396-424), and `AbortPoll::requested` is block-shared (abort_requested 349-372), so every lane that still has an unconfirmed peer returns false and runs the failing branch at 836-851. That branch zeroes `round_recv_counters` for every unconfirmed peer of its stride (844-848) and marks the round incomplete (850). A lane whose peers were all confirmed keeps counts that are valid, because it saw each peer's flag after the peer's counters. (b) The sticky word decides what later kernels read: sanitize and prepare use `only_own_rows_valid` (1270, 1616). (c) PDL: `cudaTriggerProgrammaticLaunchCompletion` is called at 722, before this block, so returning early cannot block the next kernel. (d) No warp sync is needed after the lanes diverge: the only `__syncwarp` of the block is in `start_abort_poll` (340), which every lane passes before any wait.
- reply draft: Already handled: every lane with an unconfirmed peer returns false from the wait, zeroes its unconfirmed counters and marks the round, and the PDL trigger already ran before the last-block section, `moeAlltoAllKernels.cu:722` and `:836-851`.

## [4] PRRT_kwDOKH5No86_BjyO
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270569
- path:line: cpp/tensorrt_llm/kernels/moe/communication/moeAlltoAllKernels.cu:850
- verdict: KEPT, confidence: high
- stacking: from #22600.
- evidence: `mark_round_incomplete` (269-281) is a CAS 0 -> value per active rank plus one fence; it is idempotent. It runs only in the abort path, once per failing lane, at most 32 x ep_size remote CAS per aborted dispatch (a rank failure, not a forward). Electing one lane is not possible here: lanes fail at different times and each failing lane must finish its own `round_recv_counters` zeroing; `__any_sync`/`__syncwarp` inside the divergent loop would risk deadlock with lanes still waiting. Nothing runs on the healthy path (`incomplete != 0 && lane_id == 0` at 749 is the only other call).
- reply draft: Kept: this runs only when a dispatch aborts after a rank failure and the CAS is idempotent; lanes fail at different times, so electing a single marker would need warp convergence that the divergent wait loop cannot provide.

## [5] PRRT_kwDOKH5No86_Bjyj
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270599
- path:line: cpp/tensorrt_llm/kernels/moe/communication/moeAlltoAllKernels.cu:882
- verdict: HANDLED, confidence: high
- stacking: from #22600 (the removed host check came from the earlier mask-as-host-tensor design).
- evidence: The mask is validated where it is built, on the host: `_mask_words` raises "active_rank_mask must mark the local ep_rank" (execution_state.py:45-50), used at construction (92-93) and in `install_mask` (211). `bind_execution_state` also checks the state's EP size and rank against the layer (nvlink_one_sided.py:935-943). The kernels' OR of the local bit (moeAlltoAllKernels.cu:215-221) is a documented backstop ("a rank never excludes itself"), not the validation. Second point: the launch check rejects an abort state without the incomplete-round word or without `enable_rank_mask` (moeAlltoAllKernels.cu:886-892; combine 1510-1514), and `active_rank_mask` without `enable_rank_mask` is rejected in the ops (moeAlltoAllOp.cpp:973, 1161). A layout with the word but no abort is the intended non-abort mode: the word is then only written by the check kernel and by peers that have an abort state.
- reply draft: Already handled: the mask can only be installed through `_mask_words`, which raises if it excludes the local rank, `execution_state.py:45-50`; the kernel's forced local bit is a backstop.

## [6] PRRT_kwDOKH5No86_Bjyn
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270606
- path:line: cpp/tensorrt_llm/kernels/moe/communication/moeAlltoAllKernels.cu:1435
- verdict: KEPT, confidence: medium
- stacking: from #22600.
- evidence: `only_rank` is read only in `vectorized_combine`, inside `if (threadIdx.x < TOP_K)` (1095-1105) and TOP_K <= 22 < 32, so only warp 0 reads it; the mask words are likewise loaded only for warp 0 (1354). `aborted` is block-wide through `__syncthreads_or` (1435). The CAS value `incomplete_round_value(*ptrs.flag_val)` (1439) re-reads a flag that cannot move during the combine: only `prepareCombine` (1254) and `moeA2APrepareDispatchKernel` (601) write it, both after `cudaGridDependencySynchronize()`, and the combine triggers the next launch only at its end (1456), after the CAS.
- reply draft: Kept: `only_rank` is used only by the TOP_K routing lanes, which are in warp 0, and `flag_val` cannot change during the combine because its writers wait on this kernel's completion trigger, which fires after the CAS.

## [7] PRRT_kwDOKH5No86_BjyT
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270576
- path:line: cpp/tensorrt_llm/kernels/moe/communication/moeAlltoAllKernels.cu:1587
- verdict: HANDLED, confidence: high
- stacking: from #22600 (kernel); the op wrapper `moeA2ACheckIncompleteRoundOp` is in a file #22674 touched only by a merge (1512fdffa0).
- evidence: The launch is checked by the op that calls it: `cudaGetLastError()` and `TORCH_CHECK` at moeAlltoAllOp.cpp:1229-1231, as for the other launches. The kernel is deliberately not PDL (comment at moeAlltoAllKernels.cu:1585-1586: it must start after all earlier work of the stream, whose combines it checks, completed). It is registered only for a bound execution state (execution_state.py:148-157, nvlink_one_sided.py:947), so with fault tolerance off nothing launches (FT off = main).
- reply draft: Already handled: the op checks the launch with `cudaGetLastError`, `moeAlltoAllOp.cpp:1229`, and the plain launch is deliberate, because the check must run after the forward's combines complete.

## [8] PRRT_kwDOKH5No86_BjxV
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270487
- path:line: cpp/tensorrt_llm/kernels/moe/communication/moeAlltoAllKernels.cu:1600
- verdict: KEPT, confidence: medium
- stacking: from #22600.
- evidence: The design states that blocks may see different values: moeAlltoAllKernels.cu:628-631 ("A peer may set the word while this kernel runs, so blocks may load different values") and the header comment on the word (moeAlltoAllKernels.h, "ignored within round N"). Round N's own combine value (2N+3) is ignored by `only_own_rows_valid` (253-257) precisely so that the prepare, sanitize and combine of one round decide alike. The only value that can flip mid-round is a peer's dispatch-abort value of the same round (a peer that aborted after this rank's dispatch passed). That round is aborted on every rank: its output is discarded, because `moeA2ACheckIncompleteRoundKernel` (1572-1581) reads the word with `ld.relaxed.sys` after `fence.sc.sys`, paired with the marker's `fence.sc.sys` (277-281), and marks the abort state cancelled. A block that sees a stale 0 is bounded by the abort request (wait_round_flag) and its result is dropped. The kernels load the word once per block or thread and never in a loop, so a hoisted load is not a hazard. The decisive read is the ordered one in the check kernel, which is the one that is `ld.relaxed.sys`.
- reply draft: Kept: the plain loads are best-effort by design (`moeAlltoAllKernels.cu:628-631`); a round whose word flips mid-kernel is an aborted round, and the ordered `ld.relaxed.sys` in `moeA2ACheckIncompleteRoundKernel` is what marks its output invalid.

## [9] PRRT_kwDOKH5No86_Bjzx
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270733
- path:line: cpp/tensorrt_llm/runtime/moeLoadBalancer/unbackedSlotMemory.h:94
- verdict: KEPT, confidence: high
- stacking: new in #22674 (58b4e7e127).
- evidence: The comments say what the bot says they hide: "a stray access reads or writes scratch instead of faulting" (unbackedSlotMemory.h:38-40) and "Map memory of their own (contents undefined) or the scratch" (58). The scratch is a design decision (unbacked spare slots, fixed by the user): spare slots hold no expert, and routing never reaches an unbacked slot (`get_unusable_local_slots`, eplb_expert_restore.py `release_empty_spare_slots`). Backing and loading go together: `restore_lost_experts` backs the slot, loads it, then installs the placement (eplb_expert_restore.py:477-493), and `_invalid_slots` keeps a half-written slot out of `current_placement`. Nothing reads a newly backed slot before the copy.
- reply draft: Kept: the comments already state that stray accesses hit the shared scratch and that new backing is undefined; spare slots hold no expert, and a restore backs, loads and only then installs the placement that can route to a slot.

## [10] PRRT_kwDOKH5No86_Bjz0
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270738
- path:line: cpp/tensorrt_llm/thop/moe/communication/moeAlltoAllOp.cpp:119
- verdict: KEPT, confidence: high
- stacking: #22674 changed this file only through a merge (1512fdffa0); the layout trust is from #22600 and main.
- evidence: Every offset of the layout is trusted the same way: the metainfo comes from `moe_a2a_get_workspace_layout` (moeAlltoAllOp.cpp:225-233), `readWorkspaceLayout` checks type, rank and the exact field count (105-111), and the ops check the workspace against `layout[WORKSPACE_SIZE_INDEX]` (521, 849). The incomplete-round offset is reserved in the same `calculateWorkspaceLayout` (197-199) inside that size. A layout from an older build has no such field count and is rejected at `numel() == NUM_METAINFO_FIELDS` (110), so the "old layout reads index 26 = 0" case cannot occur. Offset 0 is unambiguous because the flag value is reserved first (comment 115-116).
- reply draft: Kept: the metainfo is produced by `moe_a2a_get_workspace_layout` and checked for its exact field count and for the workspace size (`moeAlltoAllOp.cpp:110`, `:849`); the new offset is trusted like every other offset of the layout.

## [11] PRRT_kwDOKH5No86_Bjz6
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270745
- path:line: tensorrt_llm/_torch/custom_ops/cpp_custom_ops.py:998
- verdict: KEPT, confidence: medium (group G2 with [12])
- stacking: new in #22674 (58b4e7e127).
- evidence: `moe_unbacked_slot_tensor` and `moe_unbacked_slots_save_memory` are allocation ops with no tensor input; their only callers are `create_spare_slot_storage` (eplb_expert_restore.py:165-167) at weight creation, outside any traced or compiled forward (tests call them eagerly, test_moe_load_balancer.py:976, 1171). They are registered on `CompositeExplicitAutograd` so no fake is looked up on that path (moeUnbackedSlotOp.cpp:118-121 at the head). `set_backed` and `bytes_to_back` take tensors and run during restore; their fakes exist for schema-level tests. No path puts an allocation op under `FakeTensorMode`.
- reply draft: Kept: these two ops only allocate storage while weights are created, never inside a traced or compiled region, so they need no fake.

## [12] PRRT_kwDOKH5No86_Bjz_
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270756
- path:line: tensorrt_llm/_torch/custom_ops/cpp_custom_ops.py:998
- verdict: KEPT, confidence: high (group G2 with [11])
- stacking: new in #22674.
- evidence: cpp_custom_ops.py:998-1005. Fakes in this file return shapes or dummy values and do not replay the C++ `TORCH_CHECK`s (see the neighbours: `moe_hierarchical_statistic_update` returns `pass`, `memset_expert_ids` returns `pass`). The caller mistakes the bot lists (lengths, sums) are raised by the real op at `moeUnbackedSlotOp.cpp` and covered by real-GPU tests (test_moe_load_balancer.py:976-990).
- reply draft: Kept: a fake only gives the result type, like its neighbours in this file; the argument checks live in the real op and are tested on a GPU in `test_moe_load_balancer.py`.

## [13] PRRT_kwDOKH5No86_Bj0E
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270762
- path:line: tensorrt_llm/_torch/custom_ops/cute_dsl_custom_ops.py:297
- verdict: KEPT, confidence: medium (group G3 with [18])
- stacking: new in #22674 (67f2d8e0cb, 326bf67fa6).
- evidence: The value has one source: `tuner_layout_kwargs` returns `layer_load_balancer.active_slot_count_per_rank` only when `uses_spare_slots` (impl_blocks.py:330-337), i.e. `total_slot_count_per_rank - spare_slot_count` with spare_slot_count > 0 (moe_load_balancer.py:425-426), always in [1, num_local_experts). The `num_experts` passed to the ops is `self.num_slots` (grouped_gemm/nvfp4.py:440, 540, 616), so `num_experts // num_local_experts` is the EP size. The tuned layout is checked end to end with spare slots in test_moe_backend.py:1210-1423 and test_cute_dsl_moe.py:260. A backend whose weights are not slot-first cannot bind it: only leaves with `supports_spare_slots` do (MOE_DEVELOPER_GUIDE.md:269), others are rejected at selection.
- reply draft: Kept: `tuner_num_local_experts` is always the load balancer's `active_slot_count_per_rank` (one source, `impl_blocks.py:337`), only set for backends that declare spare-slot support, and `num_experts` is the slot count there.

## [14] PRRT_kwDOKH5No86_Bjxp
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270515
- path:line: tensorrt_llm/_torch/custom_ops/cute_dsl_custom_ops.py:389
- verdict: KEPT, confidence: medium
- stacking: new in #22674 (326bf67fa6).
- evidence: The two conventions are one consistent pipeline, and the docstring says so (cute_dsl_custom_ops.py:391-396): a runtime call arrives with rows padded for the runtime slots; `map_to_tuning_buckets` (413-415) turns those rows into tokens with `runtime_num_local_experts`, rounds, and maps the tokens to the row bucket of the active layout. Profiling inputs are built from those active-layout row buckets (`gen_tuning_buckets` 406-409, then `get_max_num_permuted_tokens` 345-349), so on them `infer_shape_num_tokens`/`inputs_pre_hook` correctly use the active layout. The finalize and gather runners trim the rows first (`tuner_inputs`, 3599-3620, 4554-4570), after which runtime == active. The statement "any future caller would mis-infer" is a hypothetical about code that does not exist; the helper is only built in these runners.
- reply draft: Kept: runtime rows are converted to tokens with the runtime slot count and tuned rows with the active count by design (`cute_dsl_custom_ops.py:391-415`), and profiling inputs are already in the active layout.

## [15] PRRT_kwDOKH5No86_Bjxk
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270507
- path:line: tensorrt_llm/_torch/custom_ops/cute_dsl_custom_ops.py:3486
- verdict: HANDLED, confidence: medium-high
- stacking: new in #22674 (the raise); the DeepEP count-native path is from main.
- evidence: Spare slots exist only under Wide-EP fault tolerance (`MoeLoadBalancer._spare_slot_count` returns 0; only the fault-tolerant balancer overrides it, moe_load_balancer.py:1093-1099). Count-native metadata exists only when `isinstance(moe.comm, DeepEPLowLatency)` (moe_scheduler.py:823-824). Under fault tolerance every MoE layer must use NVLinkOneSided: `moe_comms` raises for any other communication before weights load (rank_failure_model_load.py:70-77), and the factory refuses to fall back (communication_factory.py:269-275). So `use_expert_counts` with `tuner_num_local_experts` cannot be reached, and the ValueError (cute_dsl_custom_ops.py:3490-3493, 4447-4450) is a guard for a combination that cannot be built.
- reply draft: Already handled: count-native metadata needs `DeepEPLowLatency`, and under fault tolerance (the only source of spare slots) `moe_comms` rejects every communication but NVLinkOneSided, `rank_failure_model_load.py:70`.

## [16] PRRT_kwDOKH5No86_Bj0N
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270775
- path:line: tensorrt_llm/_torch/custom_ops/cute_dsl_custom_ops.py:3774
- verdict: KEPT, confidence: high
- stacking: new in #22674 (67f2d8e0cb).
- evidence: The L2 hint is chosen from the active layout on purpose (comment 3774-3777: "the shape rule ... counts the rows of the active slots"), so a spare-slot layer picks what a layer without spare slots picks, the same as its tuned tactics. The compiled kernel takes `num_local_experts=self.num_local_experts` (3799-3800) as a constructor argument, so the cache key must include the runtime count; two slot counts are two different kernels, not "identical behavior". The truncation in `rows` is the same integer formula for any layout.
- reply draft: Kept: the hint follows the active layout on purpose, so a layer with spare slots behaves as one without; the cache key keeps the runtime count because the kernel is built with it (`cute_dsl_custom_ops.py:3787-3800`).

## [17] PRRT_kwDOKH5No86_Bj0I
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270767
- path:line: tensorrt_llm/_torch/custom_ops/cute_dsl_custom_ops.py:3921
- verdict: KEPT, confidence: medium
- stacking: new in #22674 (326bf67fa6).
- evidence: `tuner_inputs` returns `inputs` unchanged when `tuner_num_local_experts is None` (3607-3608, 4561-4562), so fault tolerance off adds one comparison. With spare slots it makes views (no copies), and they are required: the autotuner keys its cache by the shapes of the inputs it gets, so the trimmed shapes must be produced on every call, hit or miss. Each op already builds a fresh runner and calls `choose_one` per call (3912-3935). Eager decode only; CUDA graph replays skip Python. No measurement shows a cost; caching the helper would save one small object per call. Not worth a second path.
- reply draft: Kept: the trimmed inputs set the autotuner's cache key, so they are needed on every call; they are views (no copies), cost nothing with fault tolerance off, and each op already builds its runner per call.

## [18] PRRT_kwDOKH5No86_Bj0R
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270782
- path:line: tensorrt_llm/_torch/custom_ops/torch_custom_ops.py:318
- verdict: KEPT, confidence: medium-high (group G3 with [13])
- stacking: new in #22674.
- evidence: Same single source as [13] (impl_blocks.py:330-337). The op slices weights `w[:tuner_num_local_experts]` (torch_custom_ops.py:314-320); only Cutlass leaves that declare `supports_spare_slots` (slot-first weights: unquantized and NVFP4) bind the kwarg (cutlass/base.py:257, MOE_DEVELOPER_GUIDE.md:269), and selection turns every other candidate down with `SPARE_SLOTS_UNSUPPORTED`. The registered schema and fake carry the argument (test_moe_backend.py:4629; torch_custom_ops.py:480).
- reply draft: Kept: the value is the load balancer's active slot count and only leaves that declare slot-first spare-slot support bind it; other backends are rejected at selection (`MOE_DEVELOPER_GUIDE.md:269`).

## [19] PRRT_kwDOKH5No86_Bj0V
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270786
- path:line: tensorrt_llm/_torch/moe/fused_moe/communication/communication_factory.py:269
- verdict: KEPT, confidence: medium-high
- stacking: new in #22674 (dcd7d87f8d merge of the fault-tolerance refusal); chains the cause with `from e`.
- evidence: communication_factory.py:262-275: invalid settings (`NVLinkOneSidedConfigError`) re-raise unchanged on every rank; any other construction failure under fault tolerance raises `ValueError(...) from e`, so the original exception and traceback are kept. Without the raise the failing rank would fall back to NVLinkTwoSided or AllGather while the others use NVLinkOneSided, which is also a collective mismatch, and fault tolerance cannot run on another strategy at all. A rank-local transient failure would hang the other ranks in the workspace allgather either way. The raise path is tested: test_communication_factory.py:631-640 (`test_fault_tolerance_reports_one_sided_error`).
- reply draft: Kept: under fault tolerance a silent fallback would split the ranks across strategies anyway, the cause is chained with `from e`, and the path is covered by `test_fault_tolerance_reports_one_sided_error`.

## [20] PRRT_kwDOKH5No86_Bj0f
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270799
- path:line: tensorrt_llm/_torch/moe/fused_moe/communication/nvlink_one_sided.py:375
- verdict: KEPT, confidence: high
- stacking: from #22600 (no commit of #22674 in this file).
- evidence: The only in-tree callers pass the flag explicitly: `_make_workspace_layout(..., rank_mask=enable_wide_ep_fault_tolerance)` (nvlink_one_sided.py:532-541) and `get_aux_data_size(..., rank_mask=enable_wide_ep_fault_tolerance)` (580-586). The instance's size comes from the same `metainfo` that the ops use (auto_workspace_size = metainfo[WORKSPACE_SIZE_INDEX], 554), and the ops reject a workspace smaller than the layout (moeAlltoAllOp.cpp:521, 849), so an undersized workspace cannot run. The default False is main's layout (FT off = main), and test_nvlink_one_sided_host.py:163-165 pins default == rank_mask=False != rank_mask=True.
- reply draft: Kept: the default is main's layout, both in-tree callers pass `rank_mask` explicitly, and the ops reject a workspace smaller than the layout they get.

## [21] PRRT_kwDOKH5No86_Bjxu
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270522
- path:line: tensorrt_llm/_torch/moe/fused_moe/communication/nvlink_one_sided.py:1165
- verdict: KEPT, confidence: high
- stacking: from #22600 (the watchdog removal is 33ac8e3770; the `active_rank_mask` refusal is f854b29102/c6056376ff, both already in 102cac8c16).
- evidence: `ep_group_health` and `alltoall_watchdog_*` are constructor kwargs of an internal `_torch` class that exist on main only for the earlier watchdog design, and no in-tree caller passes them at the head (git grep: only test_moe_execution_state.py uses `ep_group_health=` for `MoeExecutionState`). The replacement is deliberate: the kernels now take the mask and abort state from the bound execution state, and `_refuse_active_rank_mask` (963-970) gives a clear message to a caller of the old argument. The model loader binds every layer before any weight loads (model_loader.py:1499-1500, rank_failure_model_load.py:48-62), so no forward, warmup or dummy forward can reach an unbound layer in a real launch; `_rank_mask_args` (972-985) is the last line of defense with a clear RuntimeError.
- reply draft: Kept: the kwargs belong to the removed watchdog design of an internal `_torch` class that nothing in the tree passes any more; the loader binds every layer before any forward, and an unbound dispatch fails with a clear `RuntimeError`.

## [22] PRRT_kwDOKH5No86_Bj0Y
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270790
- path:line: tensorrt_llm/_torch/moe/fused_moe/communication/nvlink_one_sided.py:1218
- verdict: HANDLED, confidence: high
- stacking: from #22600.
- evidence: The sanitize op reads the abort decision from the workspace, not from arguments: `moeA2ASanitizeExpertIdsOp` passes this rank's incomplete-round word when the layout has one (moeAlltoAllOp.cpp:1205-1207), and the kernel invalidates every other rank's rows while `only_own_rows_valid` holds (moeAlltoAllKernels.cu:1596-1616). Masked and unconfirmed peers' counts are already 0 from dispatch (831, 847), so their rows are invalid by count. No mask argument is needed.
- reply draft: Already handled: sanitize reads the incomplete-round word from the workspace layout and drops every other rank's rows while it holds, `moeAlltoAllOp.cpp:1205` and `moeAlltoAllKernels.cu:1616`.

## [23] PRRT_kwDOKH5No86_Bjxz
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270529
- path:line: tensorrt_llm/_torch/moe/fused_moe/eplb_expert_restore.py:472
- verdict: KEPT, confidence: medium
- stacking: new in #22674 (58b4e7e127 and follow-ups).
- evidence: The contract is stated and tested. `plan_expert_restore` takes `current` from `current_placement()`, which masks the invalid slots with -1 (`_placement_view`, 307-312), so "a slot that a stopped restore wrote loads again" (docstring 329); `test_moe_load_balancer.py:824-841` runs that sequence (stop after one load, zero the slot, plan from `current_placement`, restore) and checks the slot reloads. `placement_before` for this rank therefore already has -1 in every invalid slot at plan time. A stale plan needs a plan computed before the interruption and restored after it; in this tree `plan_expert_restore` is called only from tests, planning raises while an iteration runs (342), and the restore API says every active rank restores the same plan the agreed `current` produced. The scenario depends on a caller that does not exist yet. If a coordinator ever holds a plan across a stopped restore, the one-line hardening would be to take this rank's `before` row from `_placement_view` in `_loaded_slots`.
- reply draft: Kept: a plan is built from `current_placement()`, which already masks slots that a stopped restore wrote, so the next plan reloads them (`eplb_expert_restore.py:307-312`, tested in `test_moe_load_balancer.py:824-841`); a plan held across a stopped restore is outside the documented use.

## [24] PRRT_kwDOKH5No86_Bjx4
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270536
- path:line: tensorrt_llm/_torch/pyexecutor/rank_failure_model_load.py:84
- verdict: HANDLED, confidence: high
- stacking: new in #22674 (58b4e7e127 touches the file); the pure-EP constraint is from #22600/main.
- evidence: Every comm that passes `isinstance(comm, NVLinkOneSided)` (rank_failure_model_load.py:70) is pure EP: its constructor raises "NVLinkOneSided only supports pure EP for MoE" unless `mapping.world_size == ep_size` (nvlink_one_sided.py:499-500). So its EP group is the whole world, `ep_rank` is the global rank, and two layers with equal `(ep_size, ep_rank)` are in one group. Distinct groups of equal size and rank cannot be built with this strategy. (Worker check 04:53: the pipeline-parallel note that stood here cited llm_args.py:7735-7770, which has no such check; removed. The pure-EP check at nvlink_one_sided.py:499-500 is verified at the head.)
- reply draft: Already handled: `NVLinkOneSided` only exists for pure EP (`world_size == ep_size`), `nvlink_one_sided.py:499`, so equal size and rank means the same group.

## [25] PRRT_kwDOKH5No86_Bjx7
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270540
- path:line: tensorrt_llm/llmapi/llm_args.py:7762 (the rewrite is at 10390-10396)
- verdict: KEPT, confidence: high
- stacking: new in #22674 (dcd7d87f8d merge).
- evidence: `modeling_v2` is read by no other validator in `llm_args.py` (only 7761, 9296, 10392); it is resolved at model load from the final args (model_loader.py:49, modeling_auto.py:54). The model is not validated with `validate_assignment` (no use in `tensorrt_llm/llmapi`), so there is no re-validation and no later toggle that revalidates. The rewrite is documented in the validator docstring (10383-10388), warns once, and only applies when fault tolerance is on; `test_wide_ep_fault_tolerance_uses_builtin_model` (test_llm_args.py:211-223) pins the result, the single warning, and that the default stays "auto" without it. 'require' is refused up front (7761).
- reply draft: Kept: nothing else reads `modeling_v2` during validation, there is no `validate_assignment`, and the documented rewrite to 'off' (with one warning) is pinned by `test_wide_ep_fault_tolerance_uses_builtin_model`.
