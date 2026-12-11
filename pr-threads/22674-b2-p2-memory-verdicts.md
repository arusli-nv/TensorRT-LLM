Summary (PR #22674 head fb8018a8e2, 21 P2 threads): REAL 0, HANDLED 4, KEPT 17. Static read of the head only; no GPU run.

Paths: `moeLB/` = `cpp/tensorrt_llm/runtime/moeLoadBalancer/`. Lines are at fb8018a8e2 (the bot's line numbers can be off by a few).

Duplicate / related groups
- G1 (host mapping of device memory, API-misuse hardening): threads 0, 1, 2, 3. All assume a caller hands the allocator a pointer it did not issue; the only callers are listed under each thread.
- G2 (abandon bookkeeping): threads 4, 7.
- G3 (unusable-slot mask and install): threads 5, 6, 9.
- G4 (mutex held across a device sync): threads 10, 18, 19, 20 (same lock-and-sync theme as thread 10, different lock).
- G5 (scratch mapped once per granule): threads 12, 13.
- G6 (planning arithmetic and granularity): threads 14, 15, 16.

Cross-cutting facts used below
- Lock order is `UnbackedSlotMemory::mMutex` then `HostAccessibleDeviceAllocator::mAllocationsMutex` (free/remap -> teardown -> `unmapDeviceMemory`, `unbackedSlotMemory.cpp:92-96`, `hostAccessibleDeviceAllocator.cpp:439`). No path takes them in the reverse order: `isUnbacked` (`unbackedSlotMemory.cpp:457`) and `getHostPtr` are called one after the other in `moeLoadBalancer.cpp:869,874`, never nested.
- Fault-tolerance (FT) recovery is one orchestrator thread: `abandon_iterations` -> `check_slots_writable` -> back spare slots -> load -> `restore_placement` (`eplb_expert_restore.py:455-491`, `:568-577`). No iteration is active or queued during any of it (`moeLoadBalancer.cpp:1301,1311`).

---

### 0. PRRT_kwDOKH5No86_Bjys
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270619
- path:line: `moeLB/hostAccessibleDeviceAllocator.cpp:387` (`memcpyToDeviceAddress`, non-GDRCopy path; group G1)
- verdict: HANDLED
- confidence: medium
- evidence:
  - `memcpyToDeviceAddress` has one caller, `copyWeightsCpu` (`moeLoadBalancer.cpp:1007`), reached only with `dstIsDeviceAddress == mFaultTolerance` (`moeLoadBalancer.cpp:1091`).
  - A slot pointer reaches it only if `addSingleWeightSlot` accepted it: under FT the pointer stays a device address only if `getHostPtr` found a recorded allocation or `isUnbacked` is true, otherwise `mWeightPtr = nullptr` (`moeLoadBalancer.cpp:868-877`), and `finalizeWeightSlot` then throws (`moeLoadBalancer.cpp:893`). A plain device pointer therefore never gets here.
  - Without GDRCopy the recorded memory is NUMA or managed, where `hostPtr == devPtr` (`hostAccessibleDeviceAllocator.cpp:485-486,504`), so the `memcpy` is valid. `isUnbacked` needs a host-accessible unbacked allocation, which `allocate` only creates with GDRCopy (`unbackedSlotMemory.cpp:335`).
  - The allocator is initialized before any layer exists (`moeLoadBalancer.cpp:1116`), so `mGdrHandle == nullptr` before `init()` cannot be observed.
  - GDRCopy path: the per-part range check is `hostAccessibleDeviceAllocator.cpp:392-394`; a hole throws, covered by `hostAccessibleDeviceAllocatorTest.cu:418-420`. A usable slot is fully mapped, because a chunk that holds any backed slot is always backed (`unbackedSlotMemory.cpp:293-300`), so the "partial write before a hole" case is a fatal error that no recovery path continues from.
- reply draft: Already handled: only slots that `addSingleWeightSlot` accepted reach this copy, and a pointer outside recorded host-accessible memory is turned into a missing slot that `finalizeWeightSlot` rejects, moeLoadBalancer.cpp:868-877.

### 1. PRRT_kwDOKH5No86_Bjxf
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270500
- path:line: `moeLB/hostAccessibleDeviceAllocator.cpp:392` (reported on `free()` of a `mapDeviceMemory` descriptor; group G1)
- verdict: KEPT
- confidence: medium
- evidence:
  - `free()` is called only with pointers from `allocate()`: `moeLoadBalancer.cpp:394/423` and the tensor deleter in `thop/moe/loadBalance/moeLoadBalanceOp.cpp:182/191`. `mapDeviceMemory` has one caller, `HostMappingConfigurator::setup` (`unbackedSlotMemory.cpp:90`), and its entries are removed only by `unmapDeviceMemory` (`unbackedSlotMemory.cpp:95`). The memory they describe is owned and freed by `UnbackedSlotMemory`.
  - The asymmetry is deliberate and commented: `unmapDeviceMemory` rejects descriptors that own device memory (`hostAccessibleDeviceAllocator.cpp:438-444`), and `mapDeviceMemory` states what the descriptor owns (`:426`).
  - The suggested guard in `free()` would protect a path with no caller; no test can reach the failure without calling the allocator against its contract.
- reply draft: Kept: `free()` only receives pointers that `allocate()` issued (moeLoadBalancer.cpp:394/423, moeLoadBalanceOp.cpp:182/191), and mapped ranges are released only through `unmapDeviceMemory`, which rejects allocator descriptors; no caller can pass one to `free()`.

### 2. PRRT_kwDOKH5No86_Bjyq
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270612
- path:line: `moeLB/hostAccessibleDeviceAllocator.cpp:428` (`recordAllocation` in `mapDeviceMemory`; group G1)
- verdict: KEPT
- confidence: medium
- evidence:
  - The only caller is `HostMappingConfigurator::setup` (`unbackedSlotMemory.cpp:90`) with `[address, address+size)` of one chunk run inside a reserved range. Runs partition the range (`unbackedSlotMemory.cpp:350-371`), so they do not overlap each other or any `allocate()` range.
  - A second setup at the same address needs a second `materialize()` on the chunk, which `CUDAVirtualMemoryChunk` forbids before `release()` (status `RELEASED`, `virtualMemory.h:132`), and `release()` runs the teardown that erases the entry first (`unbackedSlotMemory.cpp:546`).
  - `hostAccessibleDeviceAllocatorTest.cu:400-401` maps two adjacent pages and unmaps both.
- reply draft: Kept: the only caller maps each chunk run of a reserved range once, and a chunk must release (and unmap) before it can map again, so the entries cannot collide or overlap.

### 3. PRRT_kwDOKH5No86_Bjyv
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270622
- path:line: `moeLB/hostAccessibleDeviceAllocator.cpp:433` (`unmapDeviceMemory`; group G1)
- verdict: HANDLED
- confidence: medium
- evidence:
  - `unmapDeviceMemory` runs only as `HostMappingConfigurator::teardown` (`unbackedSlotMemory.cpp:93-96`), which `CUDAVirtualMemoryChunk` calls only after a successful `setup()` (`virtualMemory.h:86-87`), i.e. after `mapDeviceMemory` checked `mGdrHandle != nullptr` (`hostAccessibleDeviceAllocator.cpp:413`).
  - `shutdown()` never closes or nulls the handle (`hostAccessibleDeviceAllocator.cpp:262-267` is `#if 0`), so it stays valid for the process lifetime.
  - Host pointers: mappings change only in `setBacked`/`free`, after `cudaDeviceSynchronize` (`unbackedSlotMemory.cpp:402,510`) and with the update thread idle for every slot that is written (`check_slots_writable` at `eplb_expert_restore.py:459`; emptied spare slots are never written, `eplb_expert_restore.py:411-415`).
  - gdrwrap `unmap`/`unpin_buffer` throw only when GDRCopy is uninitialized (`gdrwrap.cpp:135-137`), which cannot be true after a successful map.
- reply draft: Already handled: teardown runs only after a successful `setup()`, which required the non-null GDRCopy handle that `shutdown()` never closes, hostAccessibleDeviceAllocator.cpp:413.

### 4. PRRT_kwDOKH5No86_Bjyz
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270628
- path:line: `moeLB/moeLoadBalancer.cpp:587` (`waitCpuStage` abandonment; group G2)
- verdict: KEPT
- confidence: medium
- evidence:
  - After an abort every remaining layer of the iteration gets `startCpuNewIter` (resets `mUpdateWeightsEnabled` and `mUpdateWeightsDone`, `:570-578`), then `waitCpuStage` returns false with `mAbandoning` set and clears `mUpdateWeightsEnabled` (`:585-593`), so no task starts. Layers that already started an update are waited for before the reset (`:1372-1375`, `waitLastUpdateDone` at `:622-630`). The next iteration resets `mUpdateWeightsDone` again at `:577`.
  - `resetAfterAbandon` (`:595-601`) hands the signal back to the CPU only after the device is idle and the worker is done (`:1366-1371`), so no kernel waits on it. The next `setGpuStage` overwrites the owner anyway (`:580-583`).
  - Zeroing `expertLoadFactor` for every layer is the documented purpose: "restart the statistics and the update plan so that every survivor updates the same layers" (`moeLoadBalancer.h:331-333`).
- reply draft: Kept: after `abandonIterations` the layers are idle by construction (device synchronized, worker done, started updates waited for), and resetting the statistics of all layers is its documented purpose, moeLoadBalancer.h:331-333.

### 5. PRRT_kwDOKH5No86_Bjy7
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270641
- path:line: `moeLB/moeLoadBalancer.cpp:728` (`installPlacement`; group G3)
- verdict: KEPT
- confidence: medium
- evidence:
  - Every check that can reject a placement runs for all layers before the first install: `validatePlacement` (`:1339-1342`) calls the same `computeReplicaCounts` that `reconfigureMaskOnly` re-runs on the same input (`:699`, `:635`, `:638-670`). After validation only CUDA or allocation failures remain, and `cudaDeviceSynchronize` just before the loop (`:1348`) already surfaces sticky errors.
  - The slot flags follow the placement, and the caller loads and backs every slot the placement fills before the call (`moeLoadBalancer.h:324-326`, `eplb_expert_restore.py:477-491`); a failed install leaves the process on the recovery path (failure = fatal, not retried per layer).
- reply draft: Kept: `restorePlacement` validates every layer before it installs any (moeLoadBalancer.cpp:1339-1342), so the install can only fail on a CUDA error that is fatal anyway, and the caller backs and loads every slot before the call (moeLoadBalancer.h:324-326).

### 6. PRRT_kwDOKH5No86_Bjy_
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270646
- path:line: `moeLB/moeLoadBalancer.cpp:1087` (the skip is at `:1075`; group G3)
- verdict: KEPT
- confidence: medium
- evidence:
  - A local slot gets `-1` only if it is unusable: `doReplication`/`doPlacement` count replicas over usable slots (`isSlotUsable`, `:66-71`; `getUsableSlotCounts`, `:73-100`) and leave marked slots at `-1` (`moeLoadBalancer.h:424`). The local rank cannot be dead (`:1276,1338`). So a usable slot always ends with an expert, and the `-1` skip fires only for empty spare slots.
  - `oldExpertId == -1` with `newExpertId >= 0` cannot occur: an empty slot is flagged unusable at install (`:730-736`) and at initial assignment (`:515-519`), and Python backs a slot before the placement that fills it (`eplb_expert_restore.py:477-483`).
  - The `-1` range is gated to FT (`:1066`); the empty-slot cases are asserted in `moeLoadBalancerTest.cpp:959-978`.
- reply draft: Kept: a usable slot always receives an expert because the placement counts only usable slots (moeLoadBalancer.cpp:66-100), so `-1` here is an empty spare slot that must be skipped.

### 7. PRRT_kwDOKH5No86_BjxN
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270478
- path:line: `moeLB/moeLoadBalancer.cpp:1370` (`abandonIterations`; group G2)
- verdict: KEPT
- confidence: medium
- evidence:
  - Between `mAbandoning.store(true)` (`:1370`) and `store(false)` (`:1383`) there is no `TLLM_CHECK`: `waitLastUpdateDone` (`:622-630`) and `resetAfterAbandon` (`:595-601`) only wait, fill and do atomics; `generateUpdatePlan` (`:1165-1187`) has no check. Only `std::bad_alloc` or `std::system_error` could escape. The `cudaDeviceSynchronize` that can throw runs before the flag is set (`:1368`).
  - If it did escape, a retry of `abandonIterations` sets and clears the flag again and no iteration may start meanwhile (`moeLoadBalancer.h:331-333`; `eplb_expert_restore.py:573-577`), so the stuck flag has no observer.
  - An RAII guard would add a type for a path with no throwing statements.
- reply draft: Kept: nothing between setting and clearing `mAbandoning` throws a TLLM check (only waits, a fill, atomics and a plan rebuild), and a retry of `abandonIterations` resets the flag before any iteration can run.

### 8. PRRT_kwDOKH5No86_BjzK
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270668
- path:line: `moeLB/moeLoadBalancer.h:153` (`getOldRankExpertIds`; related to 10)
- verdict: KEPT
- confidence: medium
- evidence:
  - The contract is documented at the declaration (`moeLoadBalancer.h:149-154`), and `getUnusableLocalSlots` is the variant meant for use during an update (`:156-159`).
  - The recovery reads happen after `abandonIterations`; `restore_lost_experts` calls `check_slots_writable`, which throws unless the weight updates ended, before reading the placement (`eplb_expert_restore.py:457-459,465`; `moeLoadBalancer.cpp:1308-1322`).
  - Tests read it between iterations (`moeLoadBalancerTest.cpp:785,885-886`).
  - Taking a lock in the getter would not remove the race (the vector swap in `copyPlacementInfoToGpu` is unlocked by design on the update thread) and would add a lock to a test and recovery accessor.
- reply draft: Kept: the getter is documented as unsafe during an update, and the restore path enforces that with `check_slots_writable` before it reads the placement, eplb_expert_restore.py:457-465.

### 9. PRRT_kwDOKH5No86_BjzD
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270656
- path:line: `moeLB/moeLoadBalancer.h:240` (`mUnusableSlots`; group G3)
- verdict: HANDLED
- confidence: high
- evidence:
  - A zero flag means usable, and a dead rank is excluded by the dead-rank mask first: `isSlotUsable` (`moeLoadBalancer.cpp:66-71`); `getUsableSlotCounts` also checks the size (`:79-83`).
  - The all-zero vector is documented (`moeLoadBalancer.h:237-240`). A rank that rejoins gets its flags rewritten from the installed placement, because `installPlacement` skips only ranks that are dead in the new mask (`moeLoadBalancer.cpp:731`).
- reply draft: Already handled: a zero flag means usable and dead ranks are excluded by the mask before the flag is read, moeLoadBalancer.cpp:69-70.

### 10. PRRT_kwDOKH5No86_Bjx9
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270545
- path:line: `moeLB/moeLoadBalancer.h:364` (`restorePlacement` holds `mWorkerThreadMutex`; group G4)
- verdict: KEPT
- confidence: medium
- evidence:
  - `restorePlacement` runs only with no iteration active or queued (`moeLoadBalancer.cpp:1301,1311,1328`), so `startIter`/`endIter` have no caller meanwhile, and the worker is idle on its condition variable (`:1395`), not waiting for the mutex. Holding the mutex across the sync is what keeps an iteration from starting during the install.
  - `abandonIterations` is the call that must release the mutex during its sync, because the worker needs the mutex to finish the iteration (`:1365-1369`); `restorePlacement` has no such need.
  - A sync that hangs because of a dead peer is excluded by the contract "every launched kernel must be able to finish" (`moeLoadBalancer.h:331-333`), which `abandonIterations` has already enforced with its own sync.
  - Lock order matches `reconfigureMaskOnly`: worker mutex, then the dead-rank mask mutex (`:1260,1267` vs `:1327,1353`).
- reply draft: Kept: `restorePlacement` runs only between iterations with the worker idle, and holding the mutex keeps an iteration from starting during the install; the sync cannot stall on a peer because `abandonIterations` has already required every kernel to finish.

### 11. PRRT_kwDOKH5No86_Bjzk
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270710
- path:line: `moeLB/unbackedSlotMemory.cpp:68` (`SlotMemoryCreator::release`)
- verdict: KEPT
- confidence: medium
- evidence:
  - The ledger deliberately counts memory that is still mapped: `HostAccessibleDeviceAllocator::free` records a release only on the paths that return the memory (`hostAccessibleDeviceAllocator.cpp:520-542`). A `cuMemRelease` that fails (other than `CUDA_ERROR_DEINITIALIZED`, which `checkDriverExitSafe` ignores, `cudaDriverWrapper.h:162-169`) did not return it, so the bytes stay counted.
  - The skipped `MemoryCounters` decrement is `LocalCreator`'s existing behavior (`virtualMemory.h:238-246`).
  - Scratch is outside the native ledger on purpose and the test documents it: `moeLoadBalancerTest.cpp:1271` ("the shared scratch, which the ledger does not count"), checked by `LedgerRecordsBackedSlotMemory` (`:1265-1280`).
- reply draft: Kept: the ledger reports memory that is still mapped, so a release that throws leaves its bytes counted (as in `HostAccessibleDeviceAllocator::free`, hostAccessibleDeviceAllocator.cpp:520), and the scratch is excluded on purpose, as moeLoadBalancerTest.cpp:1271 documents.

### 12. PRRT_kwDOKH5No86_BjyA
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270550
- path:line: `moeLB/unbackedSlotMemory.cpp:122` (group G5)
- verdict: KEPT
- confidence: medium
- evidence:
  - The CUDA rule is that `cuMemUnmap` cannot unmap a sub-range of one `cuMemMap` mapping. A range that is the union of whole `cuMemMap` mappings is not a sub-range, and the CUDA VMM striped-allocation sample unmaps such a range with one call (documentation and sample from memory; not re-checked here). Here each `cuMemMap` covers a whole chunk and the unmap covers whole chunks only: `setup` (`unbackedSlotMemory.cpp:123-143`) unmaps `[0, offset)` or `[0, mSize)` in multiples of `mChunkSize`.
  - Every multi-chunk scratch piece takes this unmap on each `remap`, and a real MoE layer (MiB-sized expert slots over a 2 MiB granule) exercises it in `test_spare_slots_unbacked_while_loading` (`tests/unittest/_torch/moe/test_moe_load_balancer.py:1107`). Not run here, because this node has no GPU.
  - Nit, not a defect: the two setup-failure unmaps (`:132`, `:140`) drop their result, while `UnicastConfigurator` logs it (`virtualMemory.h:276-282`). Optional follow-up: log a warning there.
- reply draft: Kept: each `cuMemMap` covers whole chunks and the unmap covers whole chunks only, never a sub-range of one mapping, which is what `cuMemUnmap` forbids.

### 13. PRRT_kwDOKH5No86_BjzU
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270686
- path:line: `moeLB/unbackedSlotMemory.cpp:122` (cost of the per-granule loop; group G5)
- verdict: KEPT
- confidence: medium
- evidence:
  - The loop is forced by the driver ("`cuMemMap` maps whole allocations only", `unbackedSlotMemory.cpp:111`): the scratch is one granule so that device memory stays minimal, and `mapChunk` maps it once per granule of a piece (`:227-234`).
  - It runs at allocation (model load) and when `release_empty_spare_slots` unbacks slots after a rejoin; the failover-critical step, backing a slot, is one `cuMemMap` of own memory (`UnicastConfigurator`, `:219`), not this loop. The bot itself asks only to "measure"; a larger scratch would trade HBM for fewer calls, which is a tuning choice outside this PR.
- reply draft: Kept: the per-granule mapping is required by `cuMemMap` and keeps the scratch at one granule; it costs driver calls at load and unback time, while backing a slot on failover is a single map (unbackedSlotMemory.cpp:219), so a larger scratch is a tuning follow-up.

### 14. PRRT_kwDOKH5No86_BjzX
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270692
- path:line: `moeLB/unbackedSlotMemory.cpp:267` (`plan()` fixes `mDevice`; group G6)
- verdict: KEPT
- confidence: medium
- evidence:
  - The class serves one device per process by design: the singleton and the "one device per process" check (`unbackedSlotMemory.cpp:275`, `unbackedSlotMemory.h:136-139`). A TRT-LLM rank owns one GPU, and the only call sites run on that rank's device: `create_spare_slot_storage` (`eplb_expert_restore.py:165-169`) calls `savesMemory` and `allocate` back to back.
  - An empty `setBacked` is unreachable from the op (`moeUnbackedSlotOp.cpp:69` rejects empty `tensors`) and from Python (`eplb_expert_restore.py:403-404` returns early). The message for a hypothetical C++ caller is a wording nit.
- reply draft: Kept: the singleton serves one device per process by design, and `savesMemory` and `allocate` are called back to back on the rank's own device (eplb_expert_restore.py:165-169).

### 15. PRRT_kwDOKH5No86_BjyF
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270556
- path:line: `moeLB/unbackedSlotMemory.cpp:279` (granularity from the non-RDMA property; group G6)
- verdict: KEPT
- confidence: low
- evidence:
  - `plan()` takes the minimum granularity of the plain property (`unbackedSlotMemory.cpp:278-279`), and `mapChunk` creates host-accessible chunks with `gpuDirectRDMACapable = 1` and sizes that are multiples of it (`:40-48,214-221`). No source in the repo or the CUDA documentation I recall says the RDMA-capable minimum differs on the supported hardware (GB200 / GB300), and an unsupported size fails loudly in `cuMemCreate`, not silently.
  - The host-accessible path allocates and passes with `hostAccessible=true` in `UnbackedSlotIsAddedOnlyWithFaultTolerance` (`moeLoadBalancerTest.cpp:1308-1341`, granularity-sized slots) and the adapter pins need 64 KiB alignment (`hostAccessibleDeviceAllocator.cpp:415-417`), which any granule (>= 2 MiB) meets.
  - Not verified on a GPU. If a platform ever differs, the one-line fix is to take the larger granularity of the two properties in `plan()`.
- reply draft: Kept: both properties give the same granularity on the supported GB200/GB300 platforms (the host-accessible test allocates with it, moeLoadBalancerTest.cpp:1326), and a platform that differed would fail loudly in `cuMemCreate`.

### 16. PRRT_kwDOKH5No86_Bjze
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270702
- path:line: `moeLB/unbackedSlotMemory.cpp:283` (group G6)
- verdict: HANDLED
- confidence: high
- evidence:
  - `moeUnbackedSlotTensor` takes `slotCount = sizes[0]` and `byteSize = prod(sizes) * elementSize` (`thop/moe/loadBalance/moeUnbackedSlotOp.cpp:49-51`), so `byteSize / slotCount` is exact; the layout always covers the tensor. `create_spare_slot_storage` computes the same slot bytes (`eplb_expert_restore.py:163`).
  - `slotBytes * slots` is a product of a tensor byte size that already exists in memory, so it cannot overflow `size_t`; `cuMemAddressReserve` fails on an unsatisfiable size (`unbackedSlotMemory.cpp:343`).
- reply draft: Already handled: the slot count is `sizes[0]` and the byte size is the product of all sizes, so `byteSize / slotCount` is exact, moeUnbackedSlotOp.cpp:49-54.

### 17. PRRT_kwDOKH5No86_Bjzo
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270717
- path:line: `moeLB/unbackedSlotMemory.cpp:379` (`mAllocations.emplace`)
- verdict: KEPT
- confidence: medium
- evidence:
  - If `emplace` throws `std::bad_alloc`, the local `Allocation` is destroyed and each chunk's destructor releases it (`virtualMemory.h:185-194`); that is the normal release path, and `reservation` is declared first so it frees last (`unbackedSlotMemory.h:94-95`). It terminates only if bad_alloc coincides with a driver release failure.
  - The throwing destructor is the existing `CUDAVirtualMemoryChunk` contract for every user (`virtualMemory.h:185-194`, comment at `:187-189`), not something this PR adds. An `ERRORED` chunk is not stored in an allocation: `mapChunk` returns only a materialized chunk (`unbackedSlotMemory.cpp:238-239`), and a failed `remap` leaves `mState == INVALID_STATE`, which the destructor skips (`virtualMemory.cpp:111-114`, `virtualMemory.h:190`).
- reply draft: Kept: a throwing `emplace` still releases every chunk through its destructor, and `std::terminate` would need a driver release failure at the same moment; the throwing destructor is `CUDAVirtualMemoryChunk`'s existing contract (virtualMemory.h:185-194).

### 18. PRRT_kwDOKH5No86_BjzO
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270675
- path:line: `moeLB/unbackedSlotMemory.cpp:402` (`free()` leaks on a failed sync; group G4)
- verdict: KEPT
- confidence: high
- evidence:
  - Deliberate and documented: "The synchronization fails during a CUDA graph capture that forbids it. Queued or captured work may then still use the range, so the range stays mapped and leaks" (`unbackedSlotMemory.cpp:400-401`; `unbackedSlotMemory.h:48-50`; the op comment at `moeUnbackedSlotOp.cpp:43-44`). Releasing the VA while work may still use it is the failure the leak avoids.
  - A sticky CUDA error or process exit means the context is gone, so a leaked VA range costs nothing; the log line names the pointer and device (`:410`).
- reply draft: Kept: unmapping while queued or captured work may still use the range would be worse than leaking it, which is the documented behavior (unbackedSlotMemory.cpp:400-401).

### 19. PRRT_kwDOKH5No86_BjzQ
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270680
- path:line: `moeLB/unbackedSlotMemory.cpp:402` (sync under `mMutex`; group G4)
- verdict: KEPT
- confidence: medium
- evidence:
  - The mutex protects the allocation table and the piece state that `setBacked`/`free` change after the sync; releasing it during the sync would let another caller remap the same pieces. `setBacked` holds it for the whole decision (`unbackedSlotMemory.cpp:475-541`).
  - No host callback or stream work takes this lock; the lock order with the allocator is one-directional (see cross-cutting facts), and the callers are the serialized recovery calls and model load. `isUnbacked` runs only while slots register (`moeLoadBalancer.cpp:874`), before any iteration.
- reply draft: Kept: the mutex guards the piece state that `free` and `setBacked` change right after the sync, and nothing the sync waits on takes it (the only nested lock goes one way, to the allocator), unbackedSlotMemory.cpp:383-402.

### 20. PRRT_kwDOKH5No86_Bjzt
- url: https://github.com/NVIDIA/TensorRT-LLM/pull/22674#discussion_r4781270726
- path:line: `moeLB/unbackedSlotMemory.cpp:457` (`isUnbacked`; group G4)
- verdict: KEPT
- confidence: high
- evidence:
  - One call per weight slot while the model registers (`moeLoadBalancer.cpp:874`), over the pieces of one tensor, which are runs of spare slots: negligible and before any `setBacked`/`free` is in flight.
  - The result is not cached for later use: it only decides whether the slot counts as added at registration. Under FT the slot stays at its device address and every copy resolves the host mapping per call (`hostAccessibleDeviceAllocator.cpp:392-399`), so a later remap cannot make it stale. The header states the intent (`unbackedSlotMemory.h:71-73`).
- reply draft: Kept: `isUnbacked` runs once per slot at registration, and its result is not reused, because FT copies resolve the host mapping from the device address on every call (hostAccessibleDeviceAllocator.cpp:392-399).
