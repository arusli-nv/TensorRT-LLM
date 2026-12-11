Summary (PR #22674 head fb8018a8e2, 9 P1 threads): REAL 1, HANDLED 3, KEPT 5. Static read of the head only; no GPU run.

Paths: `a2a/` = `cpp/tensorrt_llm/kernels/moe/communication/`, `moeLB/` = `cpp/tensorrt_llm/runtime/moeLoadBalancer/`, `fused_moe/` = `tensorrt_llm/_torch/moe/fused_moe/`. Lines are at fb8018a8e2 (the bot's line numbers can be off).

Cross-cutting facts used below
- Stack: this is PR 2 of 7 on PR 1 (#22600). Spare slots and the restore have no product caller before PR 6: the model loader builds the default `MoeLoadBalancer` (`tensorrt_llm/_torch/pyexecutor/model_loader.py:1490-1491`, default `load_balancer_cls` at `fused_moe/moe_load_balancer.py:1226-1229`), and the PR description names PR 6 as the caller.
- Threads 0 and 7 are on PR 1's code: `a2a/moeAlltoAllKernels.cu`, `fused_moe/communication/execution_state.py` and `llm_args.py` are identical at PR 1's head 102cac8c16 and at this head. The same verdicts hold if the bot raises them on #22600.
- Thread 2 was posted at `moeLoadBalancer.cpp:524`, which is `setInitialWeightAssignments` at this head; `abandonIterations` is at `:1357`.
- Threads 5 and 6 are the two failure paths of `UnbackedSlotMemory::remap`; the fix for 6 also covers 5.
- Reply drafts follow `.claude/skills/writing/SKILL.md`, except for the mandated "Already handled:", "Kept:" and "REAL:" labels.

---

### 0. PRRT_kwDOKH5No86_BjxG
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270464
- path:line: `a2a/moeAlltoAllKernels.cu:749` (dispatch, last-token block, `mark_round_incomplete` on lane 0)
- verdict: HANDLED
- confidence: high
- evidence:
  - The mark runs only when this block loaded a nonzero incomplete-round word, and the same load cuts every warp-0 lane's `rank_mask` down to this rank: `if (incomplete != 0) keep_only_rank_in_words(rank_mask, rank_id)` (`a2a/moeAlltoAllKernels.cu:639-647`). All 32 lanes of warp 0 run that load.
  - So every write after the mark on lanes 1-31 targets this rank's own entries only: `recv_counters[rank_id][...]` (`:760-769`), `eplb_gathered_stats[rank_id]` (`:776-789`), `completion_flags[rank_id][rank_id]` (`:804-818`) and the zeroed `round_recv_counters` (`:825-833`). No peer reads those. The payload copies before the mark also go only to this rank's own rows under the cut mask (`:685-704`).
  - The rows that peers read are this rank's combine-input rows, which the peers' combines pull (`:1536`). The header names what overwrites them: "The MoE after a dispatch may still overwrite rows of this rank that an active peer's fence combine reads" (`a2a/moeAlltoAllKernels.h:69-73`, comment at `.cu:747-748`). Those writes come from later kernels, and `prepareCombine` skips other sources' rows while the word is set (`:1268-1273`).
  - Later kernels write only after this whole grid has finished, lane 0's `fence.sc.sys` (`:280`) included: a PDL launch waits in `cudaGridDependencySynchronize` for the full primary grid. The check kernel's fence pairs with that fence (`:1568-1576`).
  - The claim's premise ("the other lanes ... store recv_counters and EPLB stats into peers") holds only for the full mask, and the mark never runs with the full mask.
- reply draft: Already handled: with the incomplete-round word set, `load_rank_mask` keeps only this rank in `rank_mask`, so the other lanes write only this rank's own counters, stats and flag, and the rows that peers read change only in the MoE kernels after this dispatch, which start once the grid and lane 0's fence have finished, moeAlltoAllKernels.cu:646.

### 1. PRRT_kwDOKH5No86_Bjwl
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270412
- path:line: `moeLB/hostAccessibleDeviceAllocator.cpp:379` (`memcpyToDeviceAddress` against `unmapDeviceMemory`)
- verdict: KEPT
- confidence: high
- evidence:
  - Only `unmapDeviceMemory` deletes a descriptor that `memcpyToDeviceAddress` reads (`:433-457`). It is reached only from `HostMappingConfigurator::teardown` (`moeLB/unbackedSlotMemory.cpp:93-96`), when a backed chunk is released by `setBacked(false)`, by the rollback of a failed `setBacked(true)`, or by `free`.
  - Backing never unmaps a host mapping: the chunk it releases maps the scratch, which has no `HostMappingConfigurator` (`unbackedSlotMemory.cpp:215-235`).
  - `setBacked(false)` unmaps only pieces none of whose slots stays backed (`:498-503`), and its only caller, `release_empty_spare_slots`, passes only the spare slots that the installed placement leaves empty (`fused_moe/eplb_expert_restore.py:411-429`). Online EPLB computes its placement under the unusable-slot mask (`moeLB/moeLoadBalancer.cpp:821-831`, mask set by `installPlacement` at `:723-741`), so it never copies into a piece that is being unmapped, and its copies finish inside the update task (`waitCopyTaskDone`, `:830`).
  - The restore backs slots only after `check_slots_writable` proves that no weight update runs (`eplb_expert_restore.py:459`, `moeLoadBalancer.cpp:1308-1322`). The slots it backs stay unusable until `restorePlacement` installs them, so the rollback of a failed backing has no copy in flight either.
  - `free` runs at model teardown, after `MoeLoadBalancer.shutdown` stops the C++ weight-update threads (`fused_moe/moe_load_balancer.py:1174-1176`; the fault-tolerant subclass at `eplb_expert_restore.py:559-560`).
  - Partly right: the allocator itself does not enforce this. That is main's existing contract. On main, `memcpyToDevice` also copies `AllocationInfo` out and drops the lock before it reads `memDesc->gdrMh`, while `free` deletes the descriptor (main 678cdbf0ee `hostAccessibleDeviceAllocator.cpp:363-376`; head `:364-377` and `:513-553`).
- reply draft: Kept: a CPU copy and an unmap never meet on one piece, because online EPLB copies only into slots its placement fills, and the unusable-slot mask keeps those out of the empty spare slots that `setBacked(false)` unmaps. Backing never unmaps a host mapping, and `free` runs after `MoeLoadBalancer.shutdown` stops the copy threads, the same contract that `memcpyToDevice` already has with `free` on main.

### 2. PRRT_kwDOKH5No86_BjxD
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270457
- path:line: posted at `moeLB/moeLoadBalancer.cpp:524`; `abandonIterations` is at `:1357-1384` at this head
- verdict: HANDLED
- confidence: high
- evidence:
  - With `mLayerUpdatesPerIter == 0`, `finalizeModel` never starts the worker or update threads (`moeLB/moeLoadBalancer.cpp:1196-1202`), so no thread runs `waitCpuStage` (`:1408-1417`). The claim's premise, "workerThread runs regardless of update count", is false.
  - Python never starts an iteration for static routing. `is_static_routing()` is `layer_updates_per_iter == 0` (`fused_moe/moe_load_balancer.py:1023-1025`), and `MoeLoadBalancerIterContext.__enter__` calls `start_iter` only for dynamic routing (`:1353-1357`).
  - No kernel waits on the layer signals either: `start_wait_gpu_stage` and `start_set_cpu_stage` launch only with `updates_enabled` (`:593`, `:623`), which is false without updates (`:1073`).
  - `checkUpdatesEnded` skips the update check for `mLayerUpdatesPerIter == 0` (`moeLoadBalancer.cpp:1314`) for the same reason: there are no updates to end.
- reply draft: Already handled: with `layerUpdatesPerIter == 0`, `finalizeModel` never starts the worker thread, and static routing starts no iteration and launches no signal kernel, so nothing can wait in `waitCpuStage`, moeLoadBalancer.cpp:1196.

### 3. PRRT_kwDOKH5No86_Bjw1
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270437
- path:line: `moeLB/unbackedSlotMemory.cpp:402` (`free`, `cudaDeviceSynchronize` from a tensor deleter)
- verdict: KEPT
- confidence: high
- evidence:
  - Unbacked slot tensors are MoE weight parameters. They are created at weight creation (`fused_moe/eplb_expert_restore.py:159-174`) and registered as module parameters (`:191-199`), and a transform that replaces their storage is refused (`:202-213`). They are freed only when the model is torn down.
  - Teardown releases the CUDA graphs first (`tensorrt_llm/_torch/pyexecutor/model_engine.py:944-948`), then shuts down the load balancer (`:950-957`), then releases the model (`:959`). Captures run on the executor thread before serving, so no free overlaps a capture.
  - The op that creates the tensor documents the constraint for any capture, not only the same thread: "Releasing its storage synchronizes the device, so the tensor must not be freed during CUDA graph capture" (`cpp/tensorrt_llm/thop/moe/loadBalance/moeUnbackedSlotOp.cpp:43-44`).
  - The EPLB slot memory on main has the same constraint: its deleter path `gdrCudaFree` calls `cudaFree` (main 678cdbf0ee `moeLB/gdrwrap.cpp:253-261`). TRT-LLM captures with `capture_error_mode="thread_local"` (`tensorrt_llm/_torch/pyexecutor/cuda_graph_runner.py:3541`).
  - Partly right: a free during a capture would also break that capture, not only leak the range, and the comment at `unbackedSlotMemory.cpp:400-401` and the header at `unbackedSlotMemory.h:48-49` mention only the leak. No code path reaches it.
- reply draft: Kept: slot tensors are MoE weights that live from weight creation until model teardown, which releases the CUDA graphs first, so no free overlaps a capture, and the op that creates them states that they must not be freed during capture. The EPLB slot memory on main carries the same constraint, since its deleter calls `cudaFree`.

### 4. PRRT_kwDOKH5No86_Bjw9
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270449
- path:line: `moeLB/unbackedSlotMemory.cpp:522` (`setBacked` rollback)
- verdict: KEPT
- confidence: high
- evidence:
  - `setBacked` promises the mapping state, not contents: "Map memory of their own (contents undefined) or the scratch at the slots ... On failure every slot keeps its state" (`moeLB/unbackedSlotMemory.h:58-60`).
  - The only caller with `backed=False` is `release_empty_spare_slots`, which passes only the spare slots that the installed placement leaves empty (`fused_moe/eplb_expert_restore.py:411-429`). No placement routes to them, so no expert weights live there.
  - In the other direction, the restore backs slots before it loads an expert into them (`eplb_expert_restore.py:476-486`), so rolling back a failed backing loses nothing either.
  - Partly right: if a rollback step fails too, for example re-creating memory under pressure, `remap` maps that piece back to the scratch (`unbackedSlotMemory.cpp:552-555`) and the loop only logs (`:529-532`). The range stays mapped. `allocation.backed` is then not updated (the throw skips `:537-540`), so it still marks those slots backed, and the next `setBacked` on that tensor maps the piece again (`:489`, `:500`). That is bookkeeping drift after two failures in a row, with no fault and no lost weights.
- reply draft: Kept: `setBacked` keeps each slot's backed or unbacked state and gives the contents of a newly backed slot as undefined, and its only unbacking caller, `release_empty_spare_slots`, passes only spare slots that the installed placement leaves empty, so no expert weights are lost. If a rollback step fails too, `remap` maps that piece back to the scratch, so the range stays mapped.

### 5. PRRT_kwDOKH5No86_Bjwq
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270421
- path:line: `moeLB/unbackedSlotMemory.cpp:547` (`remap`, `piece.chunk.release()` outside the try)
- verdict: KEPT
- confidence: medium
- evidence:
  - `release()` throws only if a teardown or the creator's release throws (`cpp/tensorrt_llm/runtime/virtualMemory.cpp:89-115`). Here that means `cuMemUnmap` (`unbackedSlotMemory.cpp:145-148`, `cpp/include/tensorrt_llm/runtime/virtualMemory.h:287-290`) or `cuMemRelease` (`virtualMemory.h:238-246`) failing. `HostMappingConfigurator::teardown` calls the `noexcept` `unmapDeviceMemory` (`unbackedSlotMemory.cpp:93-96`). `TLLM_CU_CHECK_FREE_RESOURCE` throws on any error except `CUDA_ERROR_DEINITIALIZED` (`cpp/tensorrt_llm/common/cudaDriverWrapper.h:162-169`).
  - Both calls act on a range or handle that this class created, right after `setBacked`'s `cudaDeviceSynchronize` succeeded (`unbackedSlotMemory.cpp:510`). The driver fails them then only with a broken context, where no kernel can run, so no kernel can reach the hole that the claim fears. If `cuMemUnmap` is the call that fails, the old mapping stays.
  - This matches the kept P2 verdict on a `cuMemUnmap` failure after a successful `cuMemMap` (`22674-b3-p2-rest-verdicts.md:24`).
  - Partly right on the mechanics: the failing piece is outside the rollback (`:523`), its chunk becomes ERRORED, `releaseChunks` skips it (`:246`), and a later `remap` would throw at the status check (`virtualMemory.cpp:91-92`).
  - The fix for thread 6 moves this `release()` into the guarded try at no extra cost. If that fix lands as sketched, reply "Fixed in <sha>" here instead of the draft below.
- reply draft: Kept: `release()` throws only if `cuMemUnmap` or `cuMemRelease` fails on a mapping this class made, right after `setBacked` synchronized the device without error, and the driver fails those calls then only in a broken context, where no kernel runs to reach the range. If `cuMemUnmap` is the call that fails, the old mapping stays.

### 6. PRRT_kwDOKH5No86_Bjww
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270430
- path:line: `moeLB/unbackedSlotMemory.cpp:554` (`remap`, unguarded restore in the catch)
- verdict: REAL
- confidence: medium (the behavior is certain; how often both mappings fail is not)
- evidence:
  - The restore in the catch (`moeLB/unbackedSlotMemory.cpp:552-556`) is unguarded. If it throws, its error replaces the original, `piece.chunk` stays RELEASED from `:547`, and nothing is mapped at the piece. Each configurator undoes its own partial mapping on failure (`:122-143`, `virtualMemory.h:264-285`), and the chunk in `mapChunk` releases its handle (`unbackedSlotMemory.cpp:236-238`).
  - The `setBacked` rollback covers only the pieces before the failing one (`:520-535`), so the hole stays. That breaks the class invariant "The range stays fully mapped at a fixed address, because CUDA graphs capture it" (`unbackedSlotMemory.h:35`) and the promise "On failure every slot keeps its state" (`:60`).
  - The piece can never be mapped again: every later `remap` calls `release()` on the RELEASED chunk, which `_release` refuses (`cpp/tensorrt_llm/runtime/virtualMemory.cpp:91-92`). A retried restore on this rank then always fails, and a stray access faults instead of reading the scratch.
  - Reachable without a broken context. Backing fails under memory pressure in `cuMemCreate` or `cuMemSetAccess`, and the restore's scratch mapping needs `cuMemSetAccess` again (`unbackedSlotMemory.cpp:137-142`), which can fail with the same out-of-memory error that the existing test injects (`cpp/tests/unit_tests/runtime/moeLoadBalancerTest.cpp:1205-1214`). Unbacking can fail while it creates the scratch, and its restore re-creates the piece's memory.
  - Deterministic repro with the existing hook: `sAccessGrantsToFail = 2` fails the backing's access grant and then the restore's.
  - fix, `moeLB/unbackedSlotMemory.cpp:544-558`, and the doc of `remap` at `unbackedSlotMemory.h:132`:
    ```cpp
    void UnbackedSlotMemory::remap(Piece& piece, bool hostAccessible) const
    {
        // An address holds one mapping at a time. If the new mapping fails, the old state is mapped again. CUDA graphs
        // captured the range, so the process stops if that fails too.
        try
        {
            piece.chunk.release();
            piece.chunk = mapChunk(piece.address, piece.size, !piece.backed, hostAccessible);
        }
        catch (std::exception const& error)
        {
            try
            {
                piece.chunk = mapChunk(piece.address, piece.size, piece.backed, hostAccessible);
            }
            catch (std::exception const& restoreError)
            {
                TLLM_LOG_ERROR("Remapping unbacked slot memory at 0x%llx failed (%s), and mapping it back failed (%s)",
                    static_cast<unsigned long long>(piece.address), error.what(), restoreError.what());
                std::terminate();
            }
            throw;
        }
        piece.backed = !piece.backed;
    }
    ```
    Moving `release()` into the try also covers thread 5. Assigning over an ERRORED chunk is safe, because its destructor skips a chunk with no handle (`virtualMemory.h:190`). Terminating has precedent in the runtime (`cpp/tensorrt_llm/common/ncclUtils.cpp:1210`, `cpp/tensorrt_llm/batch_manager/contextTransferCoordinator.cpp:145-159`), and it turns the hole into a process failure, which fault tolerance recovers from by restarting the rank. The alternative, rethrowing the original error and marking the allocation unusable, keeps a hole that a stray access faults on. This is the choice for the lead.
  - test: add `UnbackedSlotMemoryDeathTest.FailedRestoreAfterFailedBackingTerminates` to `cpp/tests/unit_tests/runtime/moeLoadBalancerTest.cpp`, next to `UnbackedSlotMemoryTest.FailedAccessGrantKeepsSlotUnbackedAndRetrySucceeds` (`:1282`). Allocate `(granularity, 2, {1})`, set the death test style to "threadsafe" so that the child re-executes with a fresh CUDA context, then `EXPECT_DEATH({ sAccessGrantsToFail = 2; memory.setBacked(ptr, {1}, true); }, "")`. Without the fix `setBacked` throws and leaves the piece unmapped, so the death test fails; with the fix the process terminates. Death tests already run in this tree (`cpp/tests/unit_tests/runtime/sanitizerTest.cpp:60`).
- reply draft: REAL: when both the new mapping and the restore of the old one fail, the second error escapes `remap()`, the piece stays unmapped inside a range that CUDA graphs captured, and every later `remap()` of it throws on the released chunk; fix: in `remap()`, move `piece.chunk.release()` into the try and guard the restore, so that a failed restore logs both errors and terminates the process instead of leaving a hole; test: `UnbackedSlotMemoryDeathTest.FailedRestoreAfterFailedBackingTerminates` in cpp/tests/unit_tests/runtime/moeLoadBalancerTest.cpp, which fails both access grants with `sAccessGrantsToFail = 2`

### 7. PRRT_kwDOKH5No86_Bjwe
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270407
- path:line: `fused_moe/communication/execution_state.py:148` (`check_incomplete_rounds`)
- verdict: KEPT
- confidence: high
- evidence:
  - True that nothing outside tests calls `request_abort`, `rearm`, `install_mask` or `check_incomplete_rounds` at this head (git grep over `tensorrt_llm/`). That is the stack's documented order. PR 1's description says "Nothing outside tests calls `request_abort`, `rearm`, `install_mask` or `check_incomplete_rounds` before PR 6", and this PR's description names PR 6, executor failover, as the product caller.
  - The missing check is a no-op until then, because a collective ends incomplete only after an abort request. A wait returns false only once `abort_requested` sees `abort->requested != 0` (`a2a/moeAlltoAllKernels.cu:349-372`, `:396-420`); otherwise it traps on timeout, as on main. Only `request_abort` raises that word (`execution_state.py:136-142`). The incomplete-round word is written only on those abort paths (`a2a/moeAlltoAllKernels.cu:838-851`, `:1433-1440`) or by a dispatch that already found it set (`:749-754`), so it stays 0 and the per-forward check would always find 0.
  - The file is PR 1's code: `execution_state.py` is identical at PR 1's head 102cac8c16 and at this head.
- reply draft: Kept: the callers come with executor failover in PR 6, as PR 1's description states, and until then nothing calls `request_abort`, so no collective aborts, no round is marked incomplete, and the per-forward check would always find the word 0.

### 8. PRRT_kwDOKH5No86_Bjw6
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270443
- path:line: `fused_moe/eplb_expert_restore.py:284` (`_rank_nodes`)
- verdict: HANDLED
- confidence: high
- evidence:
  - Fault tolerance accepts only the NVLinkOneSided all-to-all. The factory raises instead of falling back (`fused_moe/communication/communication_factory.py:264-273`), and `prepare_model` refuses any MoE layer without it (`tensorrt_llm/_torch/pyexecutor/rank_failure_model_load.py:66-70`).
  - NVLinkOneSided requires pure EP, `mapping.world_size == ep_size` (`fused_moe/communication/nvlink_one_sided.py:499-500`), and `world_size = tp_size * pp_size * cp_size` (`tensorrt_llm/mapping.py:155-157`). So every fault-tolerant model has pipeline and context parallel size 1, and EP rank r is global rank r. A launch with `pipeline_parallel_size > 1` fails while the model builds, before `prepare_model` returns, so the claim's "passes validation and prepare_model" is false at the second step.
  - At this head no production path creates `FaultTolerantMoeLoadBalancer` at all (see the stack fact above). PR 6 adds the caller and an explicit startup check that rejects pipeline parallelism, per this PR's description.
  - Partly right: `_validate_wide_ep_fault_tolerance_launch` checks neither PP nor CP (`tensorrt_llm/llmapi/llm_args.py:7735-7768`), so the refusal comes at model build, not at argument validation. Optional hardening that drops the assumption: `_rank_nodes` could map the global ranks in `mapping.moe_ep_group` (`tensorrt_llm/mapping.py:727`) instead of `range(ep_size)`.
  - Correction to a sibling file: `22674-b3-p2-rest-verdicts.md:215` cites `llm_args.py:7735-7770` for a PP = 1 requirement. That function has no PP check; the requirement comes from NVLinkOneSided.
- reply draft: Already handled: fault tolerance runs every MoE layer on NVLinkOneSided, which requires `world_size == ep_size`, so a launch with pipeline or context parallelism fails while the model builds, and EP rank r is always global rank r, nvlink_one_sided.py:499.
