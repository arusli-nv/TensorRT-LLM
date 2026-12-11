# PR B (#22674) remap fix, B and H versions

Contract for both versions: `setBacked` completes, or changes nothing and throws the first error, or logs both
errors and terminates the process when an old mapping cannot be restored.

## Files

| Version | Base | Files (full copies) | Patch |
|---|---|---|---|
| B | fb8018a8e2 | `b/cpp/tensorrt_llm/runtime/moeLoadBalancer/unbackedSlotMemory.{cpp,h}`, `b/cpp/tests/unit_tests/runtime/moeLoadBalancerTest.cpp` | `b.diff`, +97 -9 |
| H | 5b5fb6fe9f | `h/` with the same three paths | `h.diff`, +99 -13 |

The two diffs use repo-relative paths. Each passes `git apply --check` against its head (checked against a throwaway
index). All six files are clean under clang-format 16.0.0, the pre-commit pin. Copyright headers were already 2026
(source and header `2026`, test `2022-2026`), so no year changes. Nothing was compiled or run (see Risks).

## Decisions

1. The chunk release goes inside the try. `CUDAVirtualMemoryChunk::release` runs every teardown step and the
   creator release, then rethrows the last error (`virtualMemory.h:143-152`, `virtualMemory.cpp:89-116`). So it can
   throw after `cuMemUnmap` succeeded. A host-accessible backed piece tears down the GDRCopy mapping, then
   `cuMemUnmap`, then `cuMemRelease`. If the GDRCopy unmap or the `cuMemRelease` fails, the range is left unmapped
   (B `unbackedSlotMemory.cpp:68-100,210-240`). With the release outside the try, that error skips the map back
   and leaves the hole that thread :547 describes. Inside the try, the catch maps the old state back:
   - If the range was unmapped, the map back works and the call changes nothing.
   - If `cuMemUnmap` itself failed, the range is still mapped, so `cuMemMap` fails and the process terminates. That
     is correct: after a failed release the chunk has dropped its handle and is `INVALID_STATE`
     (`virtualMemory.cpp:108-115`), so the piece could never be remapped or freed again.
   - Assigning the old state back is safe on a released or failed chunk. The move assignment destroys the target
     first (`virtualMemory.h:170-175`), and the destructor releases nothing when the handle is 0 or the state is
     `INVALID_STATE` (`virtualMemory.h:186-194`).
2. The caller's swallowed restore failures also terminate. With the fixed `remap`, a failed rollback remap of an
   earlier piece either terminates inside `remap` (its own map back failed) or leaves the piece in the requested
   state. In the second case the call throws as if nothing changed, but the mapping and `allocation->backed`
   disagree. For example, a piece stays backed while its slots are recorded unbacked, so `bytesToBack`,
   `isUnbacked` and later byte counts are wrong, and memory is held that the caller thinks is free. The contract
   has no outcome for that, so every restore failure ends the process. A rollback redoes a mapping that the same
   call made moments earlier, under the same lock and after `cudaDeviceSynchronize`, so a failure means the driver
   or the memory is failing. The second half of thread :522 ("then it only logs") is covered by this decision too.
3. Fatal idiom: `TLLM_LOG_ERROR` for each error, then `std::terminate()`, in a `[[noreturn]] ... noexcept` helper
   `terminateAfterFailedRestore` in the file's anonymous namespace. Precedents at fb8018a8e2:
   - `cpp/tensorrt_llm/batch_manager/kv_cache_compression/nativeColdPageCodec.cpp:59-66`: a rollback that cannot
     complete logs `TLLM_LOG_ERROR("Cold-page provider rollback drain failed: %s", ...)` and calls `std::terminate()`
     in a `noexcept` function. This is the closest match, a failed rollback.
   - `cpp/tensorrt_llm/batch_manager/contextTransferCoordinator.cpp:139-145,151-159`: `TLLM_LOG_ERROR` then
     `std::abort()` inside catch handlers, where continuing would free active MPI requests. Same log-then-stop shape.
   - `cpp/tensorrt_llm/nanobind/visual_gen/coordinatorWatchdog.cpp:47-51`: the `[[noreturn]] void
     terminateWorker(pid_t) noexcept` helper shape.
   - Not library idioms: `common/opUtils.h:139,262` (`NCCLCHECK`, printf then `exit`), `opUtils.h:172,242`
     (`PLUGIN_CHECK`, `abort()`), `common/ncclUtils.cpp:1210` (`std::abort()` behind a debug assert macro), and
     `exit(1)` in kernels and benchmarks.

   `std::terminate` over `std::abort`: it runs the installed terminate handler. Called inside a catch block,
   libstdc++'s default handler also prints the active exception (the restore error) to stderr before it aborts.
   That helps at the default log level, where `TLLM_LOG_ERROR` goes to stdout. Both end in SIGABRT, a process
   failure.
4. `catch (...)` becomes `catch (std::exception const& error)` on the forward paths, so the helper can log the
   first error. Every thrower on these paths is `TLLM_CHECK`/`TLLM_CU_CHECK` (`TllmException`) or an allocation
   (`std::bad_alloc`).
5. The header contract gets one line: "On failure every slot keeps its state, or the process terminates if that
   state cannot be mapped back." B also updates the private `remap` doc.

## B version (fb8018a8e2)

- `unbackedSlotMemory.cpp`: adds `terminateAfterFailedRestore`. In `setBacked`, the rollback loop calls it on a
  failed restore, where it used to `TLLM_LOG_ERROR` and continue. In `remap`, the release moves inside the try, the
  map back gets its own try, and a failed map back calls the helper. The comment now says "If the release or the new
  mapping fails".
- `unbackedSlotMemory.h`: the `setBacked` doc and the `remap` doc state the terminate outcome.
- Test: adds the `logger.h` include, a pass-through `cuMemUnmap` hook, and two tests (see Tests).
- B through G share all four blobs (source `d9a712cf7e`, header `36d7e738da`, test `ab32d01758`, CMake
  `b253178c75`), so `b.diff` applies to C, D, E, F and G unchanged and they rebase without conflicts.

## H version (5b5fb6fe9f)

- `unbackedSlotMemory.cpp`: the same helper. The release loop over `[runBegin, runEnd)` moves into the inner try.
  `restoreOriginal` now skips old runs whose chunk is still `MATERIALIZED`, because a failed release leaves the
  later runs mapped, and mapping over them would fail. Before the move this check is a no-op, since every old run
  is released whenever `restoreOriginal` runs. Both catch blocks call the helper instead of logging and continuing.
  H already kept the first error, but it left runs unmapped when a restore failed.
- `unbackedSlotMemory.h`: the `setBacked` doc line. H has no `remap`.
- Test: the same three additions, placed after `FailedAccessGrantKeepsSlotUnbackedAndRetrySucceeds`. H's file also
  has `sAccessGrantCount` and two coalescing tests, which are unchanged.
- When H is rebased onto the fixed B, `setBacked` and the test insertion point conflict, because 0105038d39 and
  2027e49c00 rewrote this path. Resolve both to `h/`.

## Tests

| Test | Setup | With the fix | Without it |
|---|---|---|---|
| `UnbackedSlotMemoryDeathTest.FailedMapBackTerminates` | `sAccessGrantsToFail = 2`: the backed mapping's grant and the scratch map-back grant fail | logs both errors, terminates (SIGABRT) | B: the map-back error escapes `setBacked`. H: logs, throws the first error. gtest reports "threw an exception" |
| `UnbackedSlotMemoryTest.FailedReleaseKeepsSlotUnbackedAndRetrySucceeds` | `sUnmapsToFailAfterUnmapping = 1`: the scratch release unmaps, then reports failure | throws, the scratch is mapped back, the retry backs the slot | the chunk is left `INVALID_STATE` and unmapped. The retry throws "virtual memory is in status ... which cannot be released" |

- The task asked for the death test only. The second test exists because the death test passes without the release
  move, so it cannot back the :547 reply. The hook models a release that fails after its unmap ran, which is what a
  failing GDRCopy unmap or `cuMemRelease` does. Testing those for real needs GDRCopy, or leaks memory inside the
  test.
- Death-test style: `cpp/tests` has no `death_test_style` precedent. The only death tests are `ASSERT_DEATH` in
  `unit_tests/multi_gpu/ncclUtilsTest.cpp:197` and `unit_tests/runtime/sanitizerTest.cpp:60,79,112,165`, all in the
  default fork style. CUDA is initialized in the parent, so the test uses gtest's documented
  `GTEST_FLAG_SET(death_test_style, "threadsafe")` (gtest v1.15.2, `3rdparty/fetch_content.json:85-88`). gtest
  restores the flag after each test. The child re-executes the binary and runs only this test, and the statement
  runs only in the child. The suite is named `*DeathTest`, and the statement is a lambda as in
  `sanitizerTest.cpp:52-60`.
- Where `TLLM_LOG_ERROR` writes: `logger.h:402` (the `Module` overload that `TLLM_LOG`, `logger.h:460-469`, calls)
  picks `level_ < WARNING ? std::cout : std::cerr`. It uses the logger's level, not the message's. The default
  level is INFO in release builds and DEBUG in debug builds (`logger.h:269-274`); `TLLM_LOG_LEVEL` overrides it
  (`logger.cpp:203-219`). The logger is `thread_local` (`logger.cpp:229-233`). By default, errors therefore go to
  stdout, but gtest matches only stderr. The death statement sets `Logger::WARNING` first, as `loggerTest.cpp:61-62`
  does, and only in the child, so the parent's logger is unchanged.
- The matcher is `testing::AllOf(testing::HasSubstr(...), testing::HasSubstr(...))` on both log lines, following the
  file's `EXPECT_THAT(..., testing::HasSubstr(...))` use (`moeLoadBalancerTest.cpp:403-405`). It does not depend on
  whether `.` matches a newline in gtest's regex.

## gtest target

`moeLoadBalancerTest`, in `cpp/tests/unit_tests/runtime/CMakeLists.txt:107-120`. The file is the same at B and H.
The target compiles `unbackedSlotMemory.cpp` itself (line 114) with `moeLoadBalancer.cpp` (line 113). That is why the
test binary's own `cuMemSetAccess` and `cuMemUnmap` definitions intercept its calls. It links
`tllm::kernel_moe_load_balance`, `tllm::runtime_buffers`, `tllm::runtime_host_accessible_memory` and `gtest_main`
(`cpp/tests/CMakeLists.txt:105-107`), with labels `unit;runtime;gpu`. `gtest_discover_tests`
(`cpp/tests/CMakeLists.txt:137`) runs each test in its own process. Run with `CPP_TESTS=moeLoadBalancerTest` and the
filter `UnbackedSlotMemory*`.

## `UnbackedSlotMemory::remap(Piece` per PR head

Ancestry B, C, D, E, F, G, H checked pairwise with `git merge-base --is-ancestor`. E, F and G are the tips of
`fork/wide-ep-ft/E-node-supervisor`, `F-failover-rejoin` and `G-serving-multinode-docs`.

| PR | Head | `unbackedSlotMemory.cpp` blob | `remap(Piece` at | Byte-identical to B |
|---|---|---|---|---|
| B | fb8018a8e2 | d9a712cf7e | line 544 | reference |
| C | 505d0c386a | d9a712cf7e | line 544 | yes |
| D | 7d8cf8b1c7 | d9a712cf7e | line 544 | yes |
| E | 1a83100ae2 | d9a712cf7e | line 544 | yes |
| F | dcb2851826 | d9a712cf7e | line 544 | yes |
| G | eb4bd89b11 | d9a712cf7e | line 544 | yes |
| H | 5b5fb6fe9f | 90d4202e71 | absent | no; 0105038d39 replaced `Piece` and `remap` with runs, restored by `restoreOriginal` (664-681) and the catch blocks (704-733) |

## Risks

1. Not built or run: the login node has no CUDA toolkit, and this task allows no Slurm. To check, build
   `moeLoadBalancerTest`, run `UnbackedSlotMemory*`, then rebuild with only the test hunks and confirm that the two
   new tests fail as in the table.
2. The death test's child opens a second CUDA context on GPU 0 while the parent holds one. It fails under the
   EXCLUSIVE_PROCESS compute mode. The child also pays CUDA init again, and SIGABRT can write a core file where core
   dumps are on.
3. The rollback termination has no test: B's `setBacked` loop and H's outer catch. Both hooks act on the next N
   calls, so a test cannot fail a later grant after an earlier one passed. An index-based hook would cover it.
4. In B, when a rollback remap fails and its own map back fails too, the log shows those two errors, not the error
   that started the rollback. H always logs the first error.
5. A release that fails while its range stays mapped now terminates, though the old memory is still mapped. This
   is deliberate, since the chunk has lost its handle, but a reviewer may ask.
6. An unback rollback re-backs pieces with `cuMemCreate`. If another allocator in the process takes the memory
   freed moments earlier, the rank now terminates where B only logged. Thread :522's first point, that a restored
   backed piece gets fresh memory and loses its data, is not addressed.
7. A failed `cuMemRelease` inside a release leaks the old allocation and leaves the native-memory ledger high,
   because `SlotMemoryCreator::release` records the release after `LocalCreator::release` returns. This fix does
   not change that.
8. The `cuMemUnmap` hook intercepts every `cuMemUnmap` that the test binary calls directly. It passes through while
   its count is 0, like the `cuMemSetAccess` hook.

## Reply drafts

Thread at `unbackedSlotMemory.cpp:552-556` (PRRT_kwDOKH5No86_Bjww, "Restore mapChunk in remap() catch can itself
throw"):

> Fixed in <sha>: if mapping the old state back also fails, `remap` logs both errors and terminates the process, since a slot whose address CUDA graphs captured must not stay unmapped. `UnbackedSlotMemoryDeathTest.FailedMapBackTerminates` fails without it.

Thread at `unbackedSlotMemory.cpp:547` (PRRT_kwDOKH5No86_Bjwq, "remap() leaves the piece unmapped if
chunk.release() throws"):

> Fixed in <sha>: the release now runs inside `remap`'s try block, so a release that fails after unmapping the piece maps the old state back like a failed mapping does, and the process terminates if that fails too. `UnbackedSlotMemoryTest.FailedReleaseKeepsSlotUnbackedAndRetrySucceeds` fails without it.
