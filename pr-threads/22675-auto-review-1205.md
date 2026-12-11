=== id=4809278786 tensorrt_llm/_torch/moe/fused_moe/moe_load_balancer.py:1298 commit=505d0c386a
_Automated review (trtllm review harness, config v2); not manually verified._

**[P1] load_balancer_cls cannot construct FaultTolerantMoeLoadBalancer (required mapping kwarg), and the loader never passes it**

Latent defect that can already affect a reachable path.

maybe_create_moe_load_balancer instantiates load_balancer_cls(ep_rank=, ep_size=, layer_updates_per_iter=, warmup_placement=). The only subclass in the tree, FaultTolerantMoeLoadBalancer, has __init__(self, *args, mapping, **kwargs) with mapping required keyword-only, so passing it directly raises TypeError. In model_loader._timed_load, maybe_create_moe_load_balancer(config, self.mapping) is called without load_balancer_cls, so with enable_wide_ep_fault_tolerance=True the base MoeLoadBalancer (fault_tolerance=False, _spare_slot_count=0, adds_spare_slots=False) is used. No spare slots are then created and the feature is a no-op, while prepare_model still binds NVLinkOneSided execution state. Direction: have the factory select and construct the FT balancer (e.g. a partial supplying mapping), or pass a partial from model_loader.

=== id=4809278793 cpp/tensorrt_llm/thop/moe/communication/moeAlltoAllOp.cpp:975 commit=505d0c386a
_Automated review (trtllm review harness, config v2); not manually verified._

**[P1] abort_state accepted without enable_rank_mask (dispatch and combine)**

Latent today — may not fire on the current path, but the defect is real. No impact on today's default path.

resolveAbortState(abortState) is applied unconditionally. The kernel headers say 'Whether to instantiate a kernel with active-rank checks. An abort state requires it', and the op docs say abort_state is for enableRankMask. Nothing rejects abort_state with enable_rank_mask=False. The mask-free kernel variants are then launched with params.abort set, which they probably ignore or handle inconsistently, so the caller thinks aborts are armed when they are not. Suggested fix: TORCH_CHECK(!abortState.has_value() || enableRankMask, ...) in both dispatch and combine.

=== id=4809278798 cpp/tensorrt_llm/runtime/moeLoadBalancer/unbackedSlotMemory.cpp:554 commit=505d0c386a
_Automated review (trtllm review harness, config v2); not manually verified._

**[P1] remap() rollback can fail and leave a slot range unmapped under a fixed-address CUDA graph**

Latent today — may not fire on the current path, but the defect is real. No impact on today's default path.

In remap(), the piece's old mapping is released first. If mapping the new state throws, the catch block maps the old state again with another mapChunk() call, which can throw too. For example, re-creating the backed memory can hit OOM or a cuMemCreate failure right after the first failure. That second exception escapes the catch block and replaces the original one. The piece is then left with a released chunk, so the address range is unmapped while piece.backed and Allocation.backed still describe the old state. The same applies to the restore loop in setBacked(), which catches only std::exception and logs, so its 'call changes nothing' guarantee does not hold on a double failure. The slot tensor sits at a fixed address captured by CUDA graphs, so a later graph replay or CPU copy would touch an unmapped range and fault. Suggested fix: reserve or create the new mapping before releasing the old one where possible (for example, keep the scratch mapping, which is cheap and unlikely to fail). Otherwise mark the allocation or piece as poisoned on a double failure and make later calls fail loudly.

=== id=4809278806 cpp/tensorrt_llm/runtime/moeLoadBalancer/unbackedSlotMemory.cpp:520 commit=505d0c386a
_Automated review (trtllm review harness, config v2); not manually verified._

**[P1] setBacked rollback re-maps unbacked pieces with fresh uninitialised memory, losing the data of the slots that were released**

Latent today — may not fire on the current path, but the defect is real. No impact on today's default path.

If a piece was backed and holding weights, and setBacked(false) released it earlier in the same call, a later failure re-runs remap on it. remap maps new memory with cuMemCreate, so the contents are undefined. The header says 'On failure every slot keeps its state', but a previously backed slot's data is silently gone. Nothing restores or flags the loss, and the restore can itself fail on OOM and only logs. Suggested direction: either document that a rolled-back unback loses data, or do the work in two phases: map the new backed pieces first (which can fail) and unmap the pieces last (which cannot fail).

=== id=4809278810 cpp/tensorrt_llm/runtime/moeLoadBalancer/moeLoadBalancer.cpp:1361 commit=505d0c386a
_Automated review (trtllm review harness, config v2); not manually verified._

**[P1] abandonIterations() returns early when layerUpdatesPerIter == 0, leaving the worker thread unreleased**

Plausible hardening, not a proven bug.

When mLayerUpdatesPerIter == 0, abandonIterations() returns right after checkRecoveryCall() without setting mAbandoning or waiting for the worker. workerThread() runs layer->waitCpuStage() for every layer every iteration regardless of update settings. The stop flag that releases waitCpuStage() is only raised on the non-early path. After an interrupted forward in which a layer's GPU stage never ran, the worker can therefore stay spinning in moeWaitSignalForCpuStageHost for the dead iteration. A later startIter()/endIter() would then queue behind it. checkUpdatesEnded() also treats layerUpdatesPerIter == 0 as always fine, so checkSlotsWritable() and restorePlacement() do not notice. Consider handling the stop for statistics-only configurations too, or document and assert that this configuration is unsupported under fault tolerance.

=== id=4809278812 cpp/tensorrt_llm/runtime/moeLoadBalancer/moeLoadBalancer.h:323 commit=505d0c386a
_Automated review (trtllm review harness, config v2); not manually verified._

**[P1] restorePlacement replaces the dead rank mask instead of merging it with the existing one**

Plausible hardening, not a proven bug.

reconfigureMaskOnly ORs the new dead ranks into mDeadRankMask. restorePlacement builds a fresh mask from only the deadRanks argument and assigns it at the end. If the caller passes only the newly failed ranks, earlier failed ranks become live again. doPlacement and doReplication would then use their slots, and validatePlacement would count their stale entries as surviving replicas. The header comment says 'Set the failed ranks' and does not say the list must be cumulative.

=== id=4809278817 cpp/tensorrt_llm/thop/moe/communication/moeAlltoAllOp.cpp:927 commit=505d0c386a
_Automated review (trtllm review harness, config v2); not manually verified._

**[P1] No consistency check between rank-mask mode and a layout with/without incomplete-round word**

Latent today — may not fire on the current path, but the defect is real. No impact on today's default path.

The incomplete-round word presence comes only from the metainfo layout, and the mask mode comes only from enable_rank_mask, and nothing ties them together. (a) enable_rank_mask=True with a layout built without rank_mask gives incomplete_round_offset=0 and incomplete_round=nullptr, so the incomplete-round protocol is silently disabled. (b) enable_rank_mask=False on a rank_mask layout runs mask-free kernels that ignore the word, so peers following the protocol exchange differently. (c) sentinel dispatch and combine accept a rank_mask layout and ignore the word. Only the check op validates that the word exists. Suggested fix: require hasIncompleteRoundWord(offsets) == (enableRankMask) in dispatch and combine, and for abort_state.

=== id=4809278820 cpp/tensorrt_llm/kernels/moe/communication/moeAlltoAllKernels.cu:843 commit=505d0c386a
_Automated review (trtllm review harness, config v2); not manually verified._

**[P1] Zeroed recv counters of unconfirmed peers can be overwritten by a late peer write**

Latent today — may not fire on the current path, but the defect is real. No impact on today's default path.

After a dispatch abort, the lane zeroes round_recv_counters[unconfirmed] for peers whose flag it never saw. Each peer writes its count into this rank's recv_counters before publishing its flag, and that write is not tied to this rank's abort. A slow but live peer can therefore store a non-zero count after the zeroing. The comment says later kernels of the round go by these counts. Sanitize and prepare-combine only mask foreign rows via only_own_rows_valid(), which depends on the incomplete-round word holding a value other than this round's combine value. If the word equals this round's combine value (set by a peer or by the combine abort), the guard is off and the late count makes foreign rows look valid. Consider also masking by the incomplete-round state unconditionally in the aborted-round case, or documenting why a late peer write cannot occur.

=== id=4809278828 cpp/tensorrt_llm/runtime/moeLoadBalancer/unbackedSlotMemory.cpp:402 commit=505d0c386a
_Automated review (trtllm review harness, config v2); not manually verified._

**[P1] free() calls cudaDeviceSynchronize, which can invalidate an active CUDA graph capture, and holds the global mutex while it blocks**

Plausible hardening, not a proven bug.

The comment assumes a failed sync merely leaks the range. In cudaStreamCaptureModeGlobal, calling cudaDeviceSynchronize during capture returns cudaErrorStreamCaptureUnsupported and invalidates the capture, so a tensor deleter that fires during capture breaks the capture even though the code only logs. In addition, the sync runs while mMutex is held, so any other thread calling isUnbacked, setBacked, allocate or free blocks until all device work finishes. If any queued work (for example a host callback) needs one of these entry points, it will deadlock. The sync also runs once per freed tensor, which is expensive when many tensors are freed. Suggested direction: check cudaStreamGetCaptureInfo first, or defer the free to a safe point, and synchronize outside the lock after removing the entry.

