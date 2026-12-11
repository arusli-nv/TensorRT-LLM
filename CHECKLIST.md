# Wide-EP fault tolerance: master checklist (Dec 10/11 finalization)

Updated 2026-12-10 23:42 PT by the finalize worker (final: every item closed, STOP_PR_FINALIZE touched). The full history up to Dec 10 16:30 PT, with every item's
evidence, is `logs/archive/CHECKLIST_FULL_DEC09.md` (cp, unchanged). PR heads, CI counts and the user's
5-minute list: `logs/FRIDAY_EOD_HANDOFF.md`. Directive: `logs/LEAD_TO_PR_WORKER.md`, Dec 10 14:30 PT entry.

## Open (worker)

- [x] CI: all 14 PRs at 0 failed tests, Dec 10 23:42 PT. #22507 PR_Github 90791 / L0 75560 at `7227d4c34e`
  SUCCESS (87 stages SUCCESS, 2 skipped, 0 failed tests). #23668 rerun L0
  75574: the 3 stages that failed in 75511 plus 3 checks SUCCESS, 52 skipped, 0 failed tests: green. #23521 rerun L0 75575: 4 SUCCESS, 54 skipped, 0 failed tests: green. G rerun L0 75564: 3 stages SUCCESS, 55 skipped
  (reuse), 0 failed tests: green. Green since 19:55: #22506 L0 75505
  SUCCESS, H L0 75510 168,870 / 0, #23753 L0 75512 168,850 / 0. Earlier (19:20 PT: E green, L0 75503 167,975 / 0; G L0 75507 1 failed, infra (pytest_timeout
  in `test_modeling_v2_deepseek_default_shards.py`, CPU-Generic-x86-1 = FAILURE/Infra; G does not touch it) ->
  `/bot run --reuse-test` 19:21 PT. 19:27 PT: B L0 75506 166,991 / 0 and F L0 75504 168,504 / 0 green; #22507
  rerun PR_Github 90791 triggered; #22506, H, #23521, #23668, #23753 still `triggered`, ~21:00-23:00 PT).
  #22507 L0 75517 at `eda1b4f222` FAILED 17 (fail-fast aborted the rest): two tests the main merge left stale,
  no product bug. (1) `test_anthropic_routes` chat_harmony x6: main's `raw_body_has_prompt_embeds` awaits
  `raw_request.json()`, the stub had none -> stub gets `json=AsyncMock(return_value={})` (main's own pattern).
  (2) `test_recompute_chunked_and_second_recompute_replay_exact_tokens` x2 backends: the merge's port to main's
  GPU style dropped `request.py_seq_slot = _SLOT` after the second `reset_for_recompute` (which clears the slot),
  so no row was built and the stale `c` row stayed -> line restored. Fix `7227d4c34e` pushed, /bot run 19:18 PT;
  CI is the unit run (Nov 5 image cannot import Dec 10 main, 9883637).
  `python3 tools/ci_watch.py <pr>...`; re-post `/bot run` (`tools/bot_run.sh`) on infra-only failures, fix and
  verify real ones.
- [x] `H-FINAL-E2E` PASS, Dec 10 22:05 PT: smoke 9891533 on exact H + run-only MLA fix, crash (rank 5) and node
  (ranks 4-7) each 0/20480 failed, 0 streamed failed (460, 418 at kill), both rejoined, outage 2.25 / 2.85 s,
  clean stop; numbers in `logs/h-final-e2e.spec`. No push. (lead 17:27 PT item 1; rule frozen in `logs/h-final-e2e.spec` before submit): build 9893844
  (interactive; replaced 9891532, which sat 70 min on normal-QOS priority with no start estimate): COMPLETED 21:30,
  16 min, gtests 29 PASSED, test_spare_slots 67 passed, .so now holds H's `TiledScratchConfigurator`. Smoke 9891533
  RUNNING from 21:30 on nvl72113-T[01,04,11,15] at `e5f283d2fc`.
  (normal, 1 node: measure rebuilt at run commit `e5f283d2fc` = H `e015d5f28e` + run-only MLA fix, since the
  measure library held #23521's C3 C++), then 4-node smoke 9891533 (short, afterok; r1_online crash + node, one
  failure each, each followed by a rejoin). PASS = gtests/pytest pass, both failures commit and rejoin, 0 failed,
  0 streamed failed, clean stop. No push either way unless it finds a real bug.
## PRs (detail and counts in the handoff)

| PR | Head | State |
|---|---|---|
| #22535 (main) | `0a7aede15e` | green (L0 72614, 5,962 / 0), approved: user merges |
| #22506 (main) | `e6a5d63f0d` | main merged; L0 75505 SUCCESS (88 stages SUCCESS, 2 skipped), `CLEAN`, approved: user merges |
| #22507 (main) | `7227d4c34e` | main merged; L0 75517 17 failed (stale tests), fix pushed; L0 75560 SUCCESS (87 stages SUCCESS, 2 skipped), approved: user merges |
| A #22600 | `102cac8c16` | L0 73921 0 failed; label |
| B #22674 | `85c2300fe9` | review fixes pushed, L0 75506 0 failed; label; 2 human replies |
| C #22675 | `505d0c386a` | L0 73958 0 failed; label |
| D #22676 | `7d8cf8b1c7` | L0 73957 0 failed; label |
| E #22729 | `72deb6fa2d` | review fixes pushed, L0 75503 0 failed; label |
| F #22730 | `86799584bc` | review fixes + KV1 pushed, L0 75504 0 failed; label; 4 human replies |
| G #22731 | `6bf6075380` | review fixes + KV1 pushed, L0 75507 1 infra timeout; `--reuse-test` rerun L0 75564 0 failed (green); label; 3 human replies |
| H #23193 | `e015d5f28e` | review fixes + FT-off fast path, L0 75510 168,870 / 0 (UNSTABLE: label); 4-node R1 smoke 9891533 PASS; label, DCO re-run |
| #23521 L2-c3 | `2f36569c43` | rebased on H, L0 75509 1 failed = DeepSeek shard infra timeout (as G, #23668); `--reuse-test` rerun L0 75575 0 failed (green); labels, DCO |
| #23668 L2-join-in-loop | `0645526e75` | rebased on H, L0 75511 2 failed = same DeepSeek shard infra timeout as G + report-read entry; `--reuse-test` rerun L0 75574 0 failed (green); labels, DCO |
| #23753 L2-rejoin-io | `80eddf34a7` | new draft on H, L0 75512 168,850 / 0 (first build green); labels, DCO |

## Closed backlog ledger (one line each; evidence in the archive)

- `EXIT-CONNECT` CLOSED (not reproduced), Dec 10 19:58 PT: H's L0 75510 at `e015d5f28e` (168,870 / 0) ran all 8
  CPU-Generic stages (x86 1-4, arm 1-4; `test_node_supervisor.py` is in `l0_cpu.yml`) on the first attempt, all
  SUCCESS. One CI timeout (75079) in 0 of 30 local runs (9829919) and this pass: no diagnostic pushed;
  `logs/exit-connect-diag.patch` stays ready if it ever recurs.
- Reviewer-readiness audit, Dec 10 20:10 PT: all 14 PRs `MERGEABLE`; no new automated-review thread (open threads
  are the known human ones: A 2, B 2, C 8 allisonlim-nv answered, F 4, G 3); every fix SHA cited in the human-reply
  drafts is an ancestor of its PR head; the MLA patch still applies to origin/main `ddf97848ee` and is not upstream.

- `RESTORE-SECOND-SLOW` CLOSED (NOT-REPRODUCED, frozen rule in `logs/restore-pair.spec`): paired job 9885716, one
  rack, both arms valid, 0 failed requests; node 0 staged f3/f0: H 314.5/320.0 ms = 0.98x, H + syncs 307.0/305.5 ms
  = 1.00x. Intermittent on H's path (slow in 2 of 3 no-sync runs); no fix, `617c2ddb4a` unpushed.

- `POST-RESUME-SLOW` CLOSED: 9831784, slowest pass SPLIT across ranks, all HOST:forward, GC ruled out; stop-loss.
- `AUDIT-SOUNDNESS` DONE: 14/14 areas; fixes on H (`SUP-BATCH` `e5205f1a49`, `SETBACKED-COMMIT` `82a06a7892`).
- `KV1-b` DONE: one-time MLA workspace, not cumulative (9606189); `REPL-KV-QUOTA` guide fix `cdd43039e7`.
- `PERF1` CLOSED: 3-7% dip within noise (bin SD 19-25 k tok/s, n = 2).
- `PERF2` CLOSED: slow node NOT-REPLICATED (9772235); page-locking kept on H (PERF2-LOCK REPLICATES, 9781826).
- `L2-PAGEABLE-WARM` CLOSED: gate 4 FAIL offline (9796819); `wide-ep-ft/L2-lock` not pushed.
- `POP-NUMA` CLOSED: H1-H3 refuted; NUMA balancing off on the nodes.
- `L2-DEAD-RELEASE` CLOSED: the release blocks on a driver lock even in a worker thread (9814268).
- `L2-REJOIN` DONE: draft #23668 (gather 212.5 -> 2 ms, 9819659) and #23753.
- `L2-FAILOVER` DONE: draft #23521 (C3, 9719174 + 9721497).
- `L2-STARTUP` DONE: draft #23753 (replacement load 251/215 -> 118/88 s, 9702953; 2 of 4 frozen criteria
  failed, hence draft).
- `FLAKY1-3`, `OBS1`, `OBS2`, `RJ2`, `OPT-PLAN`, `SETBACKED-ROLLBACK`, `AREA11-VOTE`, `REMAP-FLOOR` DONE or CLOSED
  (on H or recorded; archive).
- Deferred to main / C++ follow-ups (not this stack), listed in the handoff:
  - `L2-HEALTHY-COST`: -0.54% steady step (0.44 of 82 ms), cost in `moe_kernels.cu`.
  - `KV-SHRINK` / `KV-GROW`: resize time linear in bytes.
  - MNNVL unmap floor: one survivor's unmap per failover, up to 482 ms (9804152).
  - `AREA4-1`: main's IPC broadcast; a crashed rank exits before its error reaches clients.
  - `KV-SHRINK-SPREAD`: the shrink groups by node (563-572 vs 212-267 ms, 9804152; NAMED fit 9814349), part of KV-SHRINK.
- `GATE-BREAKABLE-PREFILL` CLOSED (default: leave): breakable prefill graphs pass the FT gate with no known break;
  rejecting them would need evidence of failure (a one-line gate entry if ever wanted).
- `P2-2` CLOSED (bound recorded): with online EPLB a stopped restore can run ~1 s before its first `progress()`
  (offline ~40 ms; 9772235); documented, no change.
- `L2-FAILOVER` dead-handle release lead: same as `L2-DEAD-RELEASE` above, CLOSED.
- Ready patch, in no PR: MLA order-barrier race, `logs/mla-fix/mla-order-barrier-fix.patch`, `REPORT.md`,
  `PR-description.md` (GPU-proven, job 9546628).

## Rules for the worker (kept from the archive)

- No new speculative GPU probes; GPU only for the paired job above or a real CI failure.
- Never reply to humans, never `rm`, never push to origin; drafts target `feat/wide-ep-ft-mvp` only.
- Save CHECKLIST.md, FRIDAY_EOD_HANDOFF.md and PR_WORKER_LOG.md (with REFLECT) before 55 minutes per turn.
- When every item above is closed and every running build has 0 test failures: `touch logs/STOP_PR_FINALIZE`.
