<!-- PR title: [None][fix] Fix the softmax order-barrier race in PrimTS FP8 MLA decode -->

@coderabbitai summary

## Description

This PR fixes a race between the two softmax warp groups of the PrimTS `throughput_2cta` MLA decode kernel that can hang FP8 decode.

With an FP8 query and KV cache, the kernel splits softmax across two warp groups that take turns on the 128-key K tiles of a work tile. Each group reads the running row max and row sum that its peer left in tensor memory, and two named barriers, one per group, order this handoff. Before each K tile after the first, a group syncs on its own order barrier. After it publishes its correction state, it arrives on its peer's barrier. The kernel is persistent, so a CTA runs several work tiles in a row, and the groups keep taking turns across work tiles.

On main the order chain restarts at every work tile, because the first K tile of a work tile does not sync and the last one does not arrive. Nothing then orders the end of one work tile before the start of the next. A group can finish its share of a work tile, start the next one, and arrive on its peer's barrier a second time before the peer has synced for the first arrive. A named barrier counts arrivals and has no generations, so the two arrivals complete the barrier with no thread waiting on it. From then on, arrives and syncs on that barrier no longer pair up, and the kernel hangs.

The same gap could also let a group that starts the next work tile early overwrite correction state that its peer is still reading. That would give wrong output without a hang. We have not observed it, and this PR closes that gap too.

The race needs the FP8 dual-softmax schedule, which the kernel uses for an FP8 query and KV cache with a page size above 1. It also needs a CTA to run more than one work tile, with at least two K tiles in a later one. And one group must fall about a K tile behind its peer at the boundary. Large batches, many heads and multi-token queries give each CTA several work tiles, so the race shows up as an intermittent decode hang under serving load. A GPU core dump of such a hang shows group 0 blocked on order barrier 5 and group 1 on order barrier 6. BF16 decode and the single-softmax schedule used for page size 1 are not affected.

The fix closes the order chain inside each work tile:
- `TmemCorrResource._store_corr_impl` arrives on the peer's order barrier after every K tile, including the last one of the work tile.
- A new TAIL work item for each softmax group, `TmemSResource.finish_tile_order` and `finish_tile_order_odd`, consumes that last arrive. The group that did not run the work tile's last K tile syncs once there on its own order barrier.
- `create_softmax_task` adds the TAIL item only for the FP8 dual-softmax schedule.

Every arrive now has its sync in the same work tile, so no barrier state crosses a work-tile boundary. A work tile with n K tiles has n arrives and n syncs, one before each K tile after the first and one in the TAIL. Between two arrives on its peer's barrier, a group syncs once on its own barrier. That sync waits for the peer's next arrive, which the peer makes only after its sync for the first arrive returned. So on each barrier, arrives and syncs alternate. This holds for work tiles with one K tile, odd and even K tile counts, and skipped work tiles.

The cost is one more barrier arrive per work tile and one barrier sync per work tile in one group. BF16 and the single-softmax schedule are unchanged, because they get no TAIL item and their arrive is already compiled out.

PrimTS is vendored from FlashInfer. The same change is in <FlashInfer PR link>, and this PR pins that FlashInfer commit in `3rdparty/vendor_sources.lock.yaml`.

## Test Coverage

### Existing tests

`tests/unittest/_torch/attention/test_prims_ts_attention_backend.py::test_prims_ts_fp8_mla_scales_and_graph_replay` runs FP8 MLA decode with page size 32, so it uses the dual-softmax schedule and the new TAIL sync. Its sequences fit in one K tile, so it cannot reach the race.

### New test

`test_prims_ts_fp8_mla_softmax_order_across_work_tiles` in the same file forces the race:
- It plans `BatchMLADecodePagedTSWrapper` with an FP8 query and KV cache, page size 32, 128 heads, query lengths 1 and 2, and 1500 to 2300 cached tokens per sequence. The batch is at least the SM count, so every 2-CTA cluster runs two or more work tiles.
- In a spawned child process with compile caches disabled, it wraps `prims.barrier_cta_sync` so that the traced sync on `softmax_order_bar_1_id` first sleeps about 200 us on the device. Group 1 then reaches its order syncs late, and group 0 runs ahead into the next work tile.
- It passes if the child finishes ten launches within 30 s, the delayed sync was traced, and the output matches a float32 reference. Without the fix the launches deadlock and the test fails at the 30 s bound instead of hanging.

On four GB200 GPUs, in a build whose two kernel files match this PR's, both cases (query length 1 and 2) pass with the fix in 73 s and fail without it with "FP8 MLA decode did not finish within 30 s with softmax group 1 late: the softmax order barriers deadlocked".

A delay cannot deadlock a correct barrier protocol, so the test checks the protocol rather than a timing window.

### GPU validation

We ran this delay injection on one GB200 GPU with batch 152, 128 heads, page size 32, an FP8 query and KV cache, BF16 output and the persistent static scheduler. Each 2-CTA cluster runs two to four work tiles. Latency is the average of 200 warm launches timed with CUDA events, with main and this PR alternating on the same GPU.

| Case | main | This PR |
|---|---|---|
| 200 us delay, 1500 to 2300 cached tokens, query length 1 and 2 | Hangs | Completes |
| 20 us delay, 1500 to 2300 cached tokens, query length 1 and 2 | - | Completes |
| 200 us delay, 1 to 300 cached tokens, query length 1 and 2 | - | Completes |
| No delay, output against main, three shapes | - | Bitwise equal |
| No delay, latency, query length 2 | 77.6 us | 76.6 us |
| No delay, latency, query length 1 | 46.7 us | 46.3 us |

## PR Checklist

Please review the following before submitting your PR:
- PR description clearly explains what and why. If using CodeRabbit's summary, please make sure it makes sense.
- PR Follows [TRT-LLM CODING GUIDELINES](https://github.com/NVIDIA/TensorRT-LLM/blob/main/CODING_GUIDELINES.md) to the best of your knowledge.
- Test cases are provided for new code paths (see [test instructions](https://github.com/NVIDIA/TensorRT-LLM/tree/main/tests#1-how-does-the-ci-work))
- If PR introduces API changes, an appropriate PR label is added - either `api-compatible` or `api-breaking`. For `api-breaking`, include `BREAKING` in the PR title.
- Any new dependencies have been scanned for license and vulnerabilities
- [CODEOWNERS](https://github.com/NVIDIA/TensorRT-LLM/blob/main/.github/CODEOWNERS) updated if ownership changes
- Documentation updated as needed
- Update [tava architecture diagram](https://github.com/NVIDIA/TensorRT-LLM/blob/main/.github/tava_architecture_diagram.md) if there is a significant design change in PR.
- The reviewers assigned automatically/manually are appropriate for the PR.


- [ ] Please check this after reviewing the above items as appropriate for this PR.

## GitHub Bot Help

To see a list of available CI bot commands, please comment `/bot help`.
