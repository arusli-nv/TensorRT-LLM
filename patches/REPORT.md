# MLA decode dual-softmax order-barrier race: fix and GPU proof (2026-12-02)

Patch: `logs/mla-fix/mla-order-barrier-fix.patch` (against origin/main 511ee00455; 2 files, +65/-11).
Worktree: `.wideep-ft-runs/mla-fix`, branch `fix/mla-order-barrier-race`, change staged, NOT committed (see "Landing").
Proof job: 9546628 (1 node, interactive QOS, 8.5 min, COMPLETED). Logs: `logs/mla-fix/9546628/*.log`, `job-9546628.out`.

## The race
Paths are under `tensorrt_llm/_torch/attention/backends/prims_ts/kernels/mla_decode/throughput_2cta/`. Main's code
is identical at 678cdbf0ee (the production runs) and at 511ee00455.

- The FP8 dual-softmax schedule runs two softmax groups: group 0 (warps 0-3) and group 1 (warps 12-15). They
  alternate K tiles (128 keys each). The interleaved task carries the parity across persistent work tiles
  (`tasks.py:304-382`, `_cumulative_k_parity`). So, counted over all of a CTA's work tiles, group 0 runs the even
  global K steps and group 1 runs the odd ones.
- At step k > 0 of a work tile, `_finish_softmax_impl` syncs on its own order barrier (group 0: bar 5, group 1: bar 6;
  `config.py:223-224`) and then reads the peer's row max and row sum from TMEM (`resources.py:3245-3260`). After
  publishing its own correction state, `_store_corr_impl` arrives on the peer's barrier, but only if
  `loop_offset + 1 < loop_end` (`resources.py:3690-3700`). The chain therefore resets at every work tile: offset 0
  never syncs, and the last offset never arrives.
- Take a work tile A with n K tiles. The group W that ran offset n-2 arrives on Z's barrier, and Z is meant to sync on
  it at offset n-1. Because the parity carries over, W also runs offset 0 of the next work tile B, which does not wait.
  If B has 2 or more K tiles, W arrives on Z's barrier again, for B's offset 1. A named barrier counts arrivals and has
  no generations. If Z reaches its bar.sync for A's offset n-1 late, W's two arrivals (2 x 128 = 256 =
  `thread_count`) complete the barrier with no waiter. Z's bar.sync then opens a new phase that no thread ever fills.
  W next syncs on its own barrier at B's offset 2, waiting for an arrive Z never makes. Both groups hang, group 0 at
  bar 5 and group 1 at bar 6, which matches the production core (9504437).
- Inferred, not observed: the same missing edge lets W's B offset 0 `tcgen05.st` overwrite the correction slot that
  Z reads at A's offset n-1 (`load_peer_state`, peer stage = W's slot). That would be a silent wrong-output variant
  in the window before the hang. The fix closes it as well, because W's next store now follows Z's arrive, which
  follows Z's read.

## The fix
The order chain is now closed inside each work tile:
1. `_store_corr_impl` arrives on the peer's order barrier at every K tile, the last one included (the
   `has_peer_next` guard is removed).
2. A new TAIL work item per softmax group, `TmemSResource.finish_tile_order` / `finish_tile_order_odd`
   (AUXILIARY consumer work, added to `create_softmax_task` only when `use_fp8_dual_softmax_schedule` is set):
   the group that did not run the tile's last K tile, i.e. `(loop_end - loop_start) % 2 == 0`, syncs once on its
   own order barrier and so consumes that last arrive.

Why it is correct for every work-tile sequence: within a tile of n >= 1 K tiles, there are n arrivals, n - 1
interior syncs, and 1 TAIL sync, so every arrive is matched in the same tile and no state crosses the boundary. On
each barrier, arrivals and syncs strictly alternate. The next arrive on a group's barrier comes from the peer's next
step, which itself waits on this group's previous arrive, and that arrive comes after this group's sync returned.
Tiles with n = 1 (only one group runs a step; the other does just the TAIL sync), odd and even n, and skipped
tiles (k = 0: no HEAD/LOOP/TAIL) all follow. The TAIL runs for each non-skipped tile even when the group has no
loop iteration (`task.py` `_run_task_body_impl_schedule` in cutlass-dsl 4.8.0). Per-tile closing was chosen over
carrying the chain across tiles because carrying it leaves one arrive pending after the CTA's last tile. Consuming
that arrive needs a once-per-CTA prologue and epilogue, which the TS framework hoists only for `work_tile_loop`
schedules (`schedule_legacy_adapter.py:186-201`), not for this kernel's static persistent path.

Cost: one bar.sync per work tile for one group, plus one extra bar.arrive per work tile. BF16 and other
non-dual schedules are unchanged: the TAIL item is not added, and the arrive was already const-gated. The kernel
outputs are bitwise identical (below), and warm latency is unchanged or slightly lower (below).

## GPU proof (job 9546628, GB200, one GPU per stream)
Setup: the measure tree's build, whose `throughput_2cta`, `helpers` and `task_compat` match origin/main exactly. "Fix"
loads the worktree's patched `throughput_2cta` through the probe's new `--kernel-dir`, and the plan log prints the
loaded `resources.py` path. Batch 152, 128 heads, page 32, persistent static scheduler, split_kv 1, 304 / 152 work
clusters on 76 active clusters (about 2-4 work tiles per cluster), fresh compile caches.

| Case | Result |
|---|---|
| (a) main + 200 us delay before group 1's order sync, q = 2 and q = 1 | HUNG both (30 s), trace_hits 1: control reproduces |
| (b) fix + 20 us delay, q = 2 / q = 1 | completed, 56.5 / 30.3 ms per 50 launches, trace_hits 2 (interior + TAIL sync) |
| (b) fix + 200 us delay, q = 2 / q = 1 | completed, 557.8 / 295.7 ms per 50 launches |
| (b) fix + 200 us delay, short KV 1-300 (1-3 K tiles per work tile), q = 2 / q = 1 | completed, 82.7 / 49.9 ms |
| (c) undelayed outputs, main vs fix: q = 2 (two interleaved A/B pairs), q = 1, short KV q = 2 | bitwise equal in all 6 comparisons; main vs main is bitwise equal too |
| (c) float32 reference, max abs error | 0.00187 (q = 2), 0.00186 (q = 1), 0.0336 (short KV), identical for main and fix |
| Warm latency, CUDA events, 200 launches, same GPU, order main, fix, main, fix | q = 2: 77.64 / 76.65 / 77.67 / 76.63 us; q = 1: 46.67 / 46.26 us |

A delay cannot deadlock a correct barrier protocol. Main hangs under the delay and the fix completes under the same
delay, applied at every group 1 order sync (trace_hits 2 = the interior site and the new TAIL site). That is the
proof that the fix removes the race rather than shifting its timing.

## Landing (needs the user / kernel owner)
`prims_ts` is the vendored FlashInfer source `flashinfer-prims-ts`. The pre-commit `vendor-sources-check` rejects any
destination edit until it has been exported to a FlashInfer branch and pinned in `3rdparty/vendor_sources.lock.yaml`
(`3rdparty/vendor-sources.md`, "Fix vendored code" steps 1-6). So the change is staged in the worktree but not
committed, and I did not bypass the hook. Landing takes a FlashInfer PR (the canonical fix) plus a TensorRT-LLM PR
with the lock pin. Both need pushes to the user's forks and the PrimTS maintainer's agreement.

## Open risks
- Not exercised on GPU: the CLC dynamic persistent scheduler, the tree-walking TS task variant (needs a newer
  cutlass-dsl than 4.8.0), the sparse-mask softmax path, and split_kv > 1. The TAIL placement inside
  `work_tiles.skippable()` is correct by construction for these paths, but compile and run them before landing.
- There is no TensorRT-LLM regression test yet. A deterministic test needs the delay injection the probe uses, which
  is a monkeypatch of `prims.barrier_cta_sync` at trace time. Whether that belongs in FlashInfer's tests is the
  owner's call.
- No new tcgen05 fence was added after the TAIL sync. It protects only a write-after-read on the correction slot, the
  peer's `tcgen05.ld` result is consumed before its arrive, and the interior steps rely on the same pattern. The owner
  should confirm this.
- The production hang (REQ-2 open loop) is not yet re-run with the fix; the proof is standalone.

## Cleanup
- Worktree `.wideep-ft-runs/mla-fix` (branch `fix/mla-order-barrier-race`): remove with
  `git worktree remove .wideep-ft-runs/mla-fix` once the patch has moved to FlashInfer.
- Probe edits (untracked): `tools/mla_order_race_probe.py` (`--kernel-dir`, `--save-out`, `--time-iters`) and the new
  `tools/mla_fix_probe.sbatch`.
- `logs/mla-fix/9546628/*.pt` (8 saved outputs, 267 MB in total): list for deletion after review.
