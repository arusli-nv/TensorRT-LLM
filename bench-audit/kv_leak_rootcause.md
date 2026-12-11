# Survivor device memory not returned after rejoin: root cause (commit 79dc3673bb)
RFM = `tensorrt_llm/_torch/pyexecutor/rank_failure_memory.py`. Code read at 79dc3673bb; logs only, no GPU job.

## Verdict (high confidence, ~90%)
It is not a leak, and the workspace rows are not involved. Both the ~1.2 GB and the ~8.7 GB are one mechanism,
whose size follows the load at a process's first restore. The load, not chance, splits the 12 R1 runs.
1. After a restore, every interrupted request continues by recompute (`rank_failure_recovery.py:1106-1117`,
   `py_executor.py:14350-14354`). With block reuse on, all N of them go into one context step that attends
   each request's whole cached history: rank 0, job 9551777, iter 7573, 22:24:37 shows `num_ctx_requests 128,
   num_ctx_tokens 256, cached_kv_tokens 227802`. Steady serving never runs a context step like this.
2. R1's MLA layers, with fp8 KV and no chunked prefill, take `forward_context_with_cached_kv` (`mla.py:1793-1801`).
   The attention op stages fp8 K/V for the summed attended KV length (`attentionOp.cpp:3098-3112`): 40,960 B per
   token (`contextMlaWorkspaceBytesPerToken`, `attentionOp.cpp:772-790`: 128 heads x (64+128+128)). The staging
   lives in the eager attention workspace, which only grows (`attentionVariant.h:138-141`, `p.workspace.resize_`),
   and the docstring at `trtllm.py:3467-3473` says cached tokens grow it past the profiling floor. The shrink
   policy (`workspace.py:19-46`) is off for speculative models (`warmup.py:677-686`; R1 runs MTP; log
   9551777 node1:4501 "Eager workspace reclamation is disabled for speculative ...").
3. The release counts this growth as owed. `free_to_keep` (RFM:77-84) reads free memory only, after
   `empty_cache` (RFM:54-60). The pool grows only while that stays at F0, the value read before the shrink
   (RFM:296-300, 323; RFM:103-116), and a workspace that PyTorch holds is not free. So the pool stays short
   for as long as the process lives. The retry already measures free plus reserved (RFM:63-69, 492), so the
   two checks use two different measures of the same memory.
Why the first restore only: the workspace keeps its high-water mark. Later recompute steps of the same size fit
in it (rank 0, 9551777: 216,998 tokens at gen3 and 231,009 at gen7, against 227,802 at gen1), so there is no
ratchet. A replacement process repeats it at its own first restore: rank 4' at gen3 recomputed 127 requests,
fell 5.82 GB short, and owed 8.54 GB at gen7.
Why R1 only: M3.1 runs with `cache_reuse=False` (9551776 m31_none node1:709), so its recompute re-prefills
within `max_num_tokens`, and its MSA sparse attention does not stage dense fp8 K/V. R1 runs with
`cache_reuse=True` (9551777 node1:663).
Why "7 of 12": all 7 bad runs recomputed 125-128 requests per GPU at their first restore, and all 5 good runs
recomputed 31-32. The fault injections match across runs, but each job runs at one load (128 or 32 per GPU).

## Evidence: rank 0 of each job, first restore with recompute (only rank 0 prints iteration stats)
| job | recomputed | cached tokens of that context step | owed at the next shrink (GB) |
|---|---|---|---|
| 9551777 / 9554905 / 9554909 / 9554907 | 128/127/128/128 | 227,802 / 183,504 / 212,532 / 217,879 | 8.30 / 6.56 / 7.74 / 8.19 |
| 9556161 / 9556124 / 9557542 | 128/128/125 | 192,560 / 170,372 / 197,874 | 7.19 / 5.98 / 7.63 |
| 9551781 / 9551779 / 9553669 / 9555541 / 9556942 | 32/32/31/32/32 | 52,321 / 48,927 / 45,742 / 41,529 / 50,829 | 1.34 / 1.27 / 1.24 / 1.21 / 1.39 |
A least-squares fit over all 12 gives 39,876 B/token (the formula gives 40,960) and -0.62 GB, with residuals
<= 0.36 GB. The intercept is the capacity the workspace already held: at least 4 x 8192 tokens x 40,960 B =
1.34 GB (`kv_buf_tokens` floor, `attentionOp.cpp:3107-3108`), less noise. If a 3.77 GB row were held in the bad
runs only, the bad runs would sit 3.77 GB above the line. Their intercepts (0.47-1.03 GB) fall in the good runs'
range (0.49-0.80 GB).
Timing: rank 4 was killed at 22:24:33 and ended at 22:24:34 (node1:5265-5267). Rank 0 ran the recompute step,
then the release at 22:24:37 (node0:47226-47227). By then the old row's importer was gone, and the growth was
already in place.
The audit's numbers fit. Its "~2.3 rows" is a coincidence of load (node1 ranks: 8.48-8.69 GB). Its identity
free+quota+backed is not conserved: PyTorch's live memory sits outside it. The conserved identity is
free+reserved+quota+backed.

## Q1 checklist: what else could hold memory or the old row (none found)
- Old row W0 on a survivor: remap unmaps and releases its own handle and every imported row when all rows are
  fresh (`membership_mnnvl_memory.py:132-137, 158-177`; `mnnvl_memory.py:972-995`). Fabric export keeps no fd;
  POSIX fds, remote fds and pidfds close in `finally` (`mnnvl_memory.py:799-813`). Torch views of the rows
  (`as_torch_strided_tensor`, `staging_workspace`, `execution_state.py:167-175`) are address views only.
  `absent_rows_on_scratch` is False for the all-to-all workspace (`membership_mnnvl_memory.py:104`). Only the
  host exchange sets it (`mnnvl_host_exchange.py:67`), and its rows are small. One NVLinkOneSided workspace of
  3,767,026,432 B exists per process (node1:747-750). MTP shares it, as the fit's 1x slope shows.
- Allocations made during the restore and not freed: spare slots are counted in `backed` and released
  (`eplb_expert_restore.py:835-868`). The KV pool is native memory (`cudaVirtMem.cpp`). No CUDA graph is captured
  after warmup (`eplb_expert_restore.py:838-841`). The only lasting growth is the attention workspace above.

## Fix: `kv_leak_fix.patch` (applies to 79dc3673bb and to fork F/H heads; `git apply --check` passes)
Measure the release cap with one quantity: free memory plus PyTorch's reserve, read after `empty_cache`. The retry
already uses it (RFM:63-69). In `StartupMemory.free_to_keep`, PyTorch allocations move memory only within that
sum, so the pool falls short only of memory held outside the caching allocator, such as workspace rows that an
excluded process still maps or any native leak. The cap still guards those. Memory that serving allocates (a
grown attention workspace) no longer counts against the pool. After the rejoin the pool is back at startup
quota less backed slots, and free memory is lower by the workspace growth, the same as FT-off serving after the
same growth (rank 0, 9551777: 82.8 GB free before the failure, ~74.5 GB after).
Tests: `test_release_regains_memory_past_serving_allocations` (CPU, the `_Device` mock gains `allocate`) and
`test_serving_allocation_leaves_free_to_keep_unchanged` (new GPU file: a 512 MiB torch allocation changes
`free_to_keep` by < 64 MiB). Traced by hand: both fail at 79dc3673bb (quota 54 instead of 58 MiB; -512 MiB) and
pass with the fix. The existing `test_release_never_charges_serving_memory` and the retry tests are unchanged:
the mock's `take` stays outside PyTorch. Only py_compile ran (no torch on the login node).
Trade-off for the user: the workspace keeps its grown capacity (up to 40,960 B x max_batch_size x max_seq_len =
12.1 GB here), now taken from free memory instead of from the KV pool. Returning it too is a main-side change,
not FT's: bound the dense fp8 context-MLA staging under block reuse, either with chunked prefill (staging bounded
by `chunked_prefill_buffer_batch_size x max_num_tokens`, `trtllm.py:3582-3599`; unverified on this path) or by
letting the reclaimer run with MTP. Docs to update with the fix: DESIGN.md's "capped by the memory actually free"
and FT guide 225-227 become "capped by memory held outside PyTorch's caching allocator".

## Probe: one R1 job, needed only to validate the fix
Code reading attributes the memory. The GPU job is needed to validate the fix, and the same job can confirm
the attribution. Setup: R1 offline, 128 req/GPU, crash rank 4 then rejoin, two launches in one 4-node job
(control 79dc3673bb, then fix). Run-only log line, not committed, at five points: before the shrink
(`kv_cache_shrunk_by`), after `remap_workspaces`, before `_rearm`, after each of the first 3 steps after resume,
and in `release()` before `_grow_kv_cache_pool`:
`logger.info(f"MEMPROBE rank={rank} gen={gen} at={point} free={torch.cuda.mem_get_info()[0]} reserved={torch.cuda.memory_reserved()} allocated={torch.cuda.memory_allocated()} attn_ws={executor.model_engine.attn_metadata.workspace.untyped_storage().nbytes()} kv_quota={kv.gpu_quota} backed={backed}")`
Per node, in the background: `nvidia-smi --query-compute-apps=timestamp,pid,gpu_bus_id,used_memory --format=csv,noheader -lms 500`.
Pass criteria, fixed now:
- Control: `attn_ws` and `allocated` jump at the recompute step by 40,960 x (cached+new tokens) less the prior
  capacity, within 5%.
- Control: free+reserved returns to its pre-shrink value within 0.3 GB once the killed pid leaves nvidia-smi.
- Fix: the KV quota reaches startup less backed, within one allocation unit, within 5 s of that.
Any other outcome reopens the attribution.

## PR target
`rank_failure_memory.py` comes from df9dda17a2 "[None][feat] Wide-EP fault tolerance: executor failover and
rejoin" (PR 6 / F, [#22730](https://github.com/NVIDIA/TensorRT-LLM/pull/22730), `wide-ep-ft/F-failover-rejoin`).
The file is byte-identical at 79dc3673bb and at the fork heads of F and H. STATUS.md says not to modify PRs 1-7,
so the fix goes as one commit on `wide-ep-ft/H-follow-ups` (draft
[#23193](https://github.com/NVIDIA/TensorRT-LLM/pull/23193)), or into F if F is re-cut. Title:
`[None][fix] Wide-EP fault tolerance: grow the KV cache pool back past PyTorch allocations made since the restore`.

## Red team (run once)
- "W0 is still held in bad runs": refuted by the shared intercept and by the killed process ending before the
  release. Later rows return within 3 s.
- "The KV v2 shrink keeps its physical pages": the shrink size is the same in good and bad runs (3.77 GB on
  rank 0), but the loss follows cached tokens, not shrink size.
- "Caching-allocator fragmentation": `empty_cache` runs before every reading, and fragmentation would not match
  the 40,960 B/token slope.
- Open: the exact capacity before the burst (the intercept's ±0.3 GB). The fit comes from rank 0 only, and the
  node1 ranks' cached tokens are not logged. The probe settles both.
