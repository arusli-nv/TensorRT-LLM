# Wide-EP FT: Friday Dec 11 EOD handoff

Written 2026-12-10 ~15:50 PT by the PR worker (finalization directive of 14:30 PT). The worker updates the
"Latest CI" column as builds finish; `python3 .wideep-ft-runs/claude/tools/ci_watch.py <pr>...` prints the
live state of any PR (head, newest CI bot comment, L0 counts, failed tests).

**Worker status, Dec 10 23:42 PT: done, `logs/STOP_PR_FINALIZE` touched.** All 14 PRs at 0 failed tests
(#22507's rebuild L0 75560 SUCCESS was the last). Every backlog item is closed: EXIT-CONNECT (H's CPU
stages all passed), RESTORE-SECOND-SLOW (9885716, NOT-REPRODUCED) and H-FINAL-E2E (4-node R1 crash + node loss on
exact H, 0/40,960 failed, both rejoined; 9891533, `logs/h-final-e2e.spec`). No Slurm job runs.
Root cause of the 15:46–16:22 shell block:
`/home/arusli/.local/bin/cursor-agent` auto-updated at 14:32 PT from `2026.12.04-3564be9` to `2026.12.10-bbb5732`,
which breaks headless `-p --auto-review`. `run_pr_finalize.sh` now pins `2026.12.04-3564be9` (smoke-tested OK) and
backs off 10 min on quick CI-polling turns (<180 s) so overnight runs burn minimal tokens while watching all 10 CI builds.

## 1. The 14 PRs

All A-H and Lane 2 PRs target `feat/wide-ep-ft-mvp` (678cdbf0ee). "UNSTABLE, 0 failed" means the L0 build had no
test failure; the multi-GPU stages were skipped because `ci: full pre-merge approved` is missing.

| PR | Head (fork) | Latest CI: PR_Github / L0 pipeline | Tests passed / failed | State | Labels needed |
|---|---|---|---|---|---|
| [#22535](https://github.com/NVIDIA/TensorRT-LLM/pull/22535) (main) | `0a7aede15e` | 87504 / 72614 SUCCESS | 5,962 / 0 | Approved, green: merge | none |
| [#22506](https://github.com/NVIDIA/TensorRT-LLM/pull/22506) (main) | `e6a5d63f0d` (origin/main merged in, fast-forward) | 90732 / 75505 SUCCESS (88 stages SUCCESS, 2 skipped; the report gives no counts) | 0 failed | Approved, `CLEAN`: merge | none |
| [#22507](https://github.com/NVIDIA/TensorRT-LLM/pull/22507) (main) | `7227d4c34e` (main merge `eda1b4f222` + test fix) | 90744 / L0 75517 FAILURE at `eda1b4f222`: 154,838 / 17, two tests the merge left stale; fix pushed, `/bot run` 19:18 PT; 90791 / L0 75560 SUCCESS at `7227d4c34e` (87 stages SUCCESS, 2 skipped) | 0 failed | Approved, green: merge | none |
| A [#22600](https://github.com/NVIDIA/TensorRT-LLM/pull/22600) | `102cac8c16` | 88975 / 73921 UNSTABLE | 10,445 / 0 | Approved | `ci: full pre-merge approved` |
| B [#22674](https://github.com/NVIDIA/TensorRT-LLM/pull/22674) | `85c2300fe9` (pushed today) | 90734 / 75506 UNSTABLE | 166,991 / 0 | Approved; 2 human threads | `ci: full pre-merge approved` |
| C [#22675](https://github.com/NVIDIA/TensorRT-LLM/pull/22675) | `505d0c386a` | 89011 / 73958 UNSTABLE | 754 / 0 | Approved | `ci: full pre-merge approved` |
| D [#22676](https://github.com/NVIDIA/TensorRT-LLM/pull/22676) | `7d8cf8b1c7` | 89010 / 73957 UNSTABLE | 129 / 0 | Approved, 0 open threads | `ci: full pre-merge approved` |
| E [#22729](https://github.com/NVIDIA/TensorRT-LLM/pull/22729) | `72deb6fa2d` (pushed today) | 90731 / 75503 UNSTABLE | 167,975 / 0 | Draft, approved | `ci: full pre-merge approved` |
| F [#22730](https://github.com/NVIDIA/TensorRT-LLM/pull/22730) | `86799584bc` (pushed today) | 90730 / 75504 UNSTABLE | 168,504 / 0 | Draft; 4 human threads | `ci: full pre-merge approved` |
| G [#22731](https://github.com/NVIDIA/TensorRT-LLM/pull/22731) | `6bf6075380` (pushed today) | 90735 / 75507: 1 infra timeout (DeepSeek shard test, CPU runner); `--reuse-test` rerun 90794 / 75564 UNSTABLE, 0 failed | 168,772 / 0 after rerun | Draft, approved; 3 human threads | `ci: full pre-merge approved` |
| H [#23193](https://github.com/NVIDIA/TensorRT-LLM/pull/23193) | `e015d5f28e` (pushed today) | 90738 / 75510 UNSTABLE | 168,870 / 0 | Draft | `ci: full pre-merge approved`; DCO re-run |
| L2-c3 [#23521](https://github.com/NVIDIA/TensorRT-LLM/pull/23521) | `2f36569c43` (rebased on H) | 90737 / 75509 FAILURE: 1 infra (DeepSeek shard pytest_timeout on CPU-Generic-x86-1, as G and #23668); `--reuse-test` rerun 90806 / 75575 UNSTABLE, 0 failed | 166,754 / 0 after rerun | Draft | `api-compatible`, `ci: full pre-merge approved`; DCO re-run |
| L2-join-in-loop [#23668](https://github.com/NVIDIA/TensorRT-LLM/pull/23668) | `0645526e75` (rebased on H) | 90739 / 75511 FAILURE: 2 infra (DeepSeek shard pytest_timeout on CPU-Generic-x86-1, as G, + an unreadable report); `--reuse-test` rerun 90805 / 75574 UNSTABLE, 0 failed | 166,797 / 0 after rerun (rerun: 10,278 / 0) | Draft | `api-compatible`, `ci: full pre-merge approved`; DCO re-run |
| L2-rejoin-io [#23753](https://github.com/NVIDIA/TensorRT-LLM/pull/23753) | `80eddf34a7` (on H) | 90740 / 75512 UNSTABLE (first build) | 168,850 / 0 | Draft, opened today | `api-compatible`, `ci: full pre-merge approved`; DCO re-run |

Checks that fail but are not code failures:
- DCO on H, #23521, #23668 and #23753: "could not be evaluated": the DCO app reads at most 250 commits and these PRs
  carry 263 (H stacks A-G plus their review merges). All 263 are signed off (checked locally with `git log`). The
  API rejects a re-request from the worker (404); click "Re-run" on the DCO check in each PR's Checks tab.
- `Check LLM API Compatibility Label` on #23521, #23668, #23753: fails only until `api-compatible` is added (the
  API changes it flags are H's, which carries the label).

## 2. Five-minute checklist for the user

1. Labels (1 min). Add `ci: full pre-merge approved` to A-H, #23521, #23668, #23753; add `api-compatible` to
   #23521, #23668, #23753. Then post `/bot run` on any PR whose last build ran before the label (A, C, D at least),
   one comment per minute (Blossom refuses near-simultaneous ones).
2. DCO (1 min). Checks tab, DCO, "Re-run" on #23193, #23521, #23668, #23753.
3. Merge (30 s). #22535 and #22506 are approved and green; they need a write-access reviewer (brnguyen2,
   chienchunhung or JunyiXu-nv) to merge. #22507 too: rebuild L0 75560 SUCCESS (Dec 10 23:42 PT).
4. Human replies (2 min, paste and edit). Each draft is a verified verdict; the fix commit is already pushed.
   - B #22674, chienchunhung:
     - `eplb_expert_restore.py:319` (placement read race): `logs/pr-threads/22674-human-312.md`; fixed in `93f9e43382`.
     - `eplb_expert_restore.py:577` (hang when a forward ends early): `logs/pr-threads/22674-human-560.md`; fixed in `85c2300fe9`.
   - F #22730, chienchunhung:
     - `rank_failure_recovery.py:1045` (thinking budget at replay): `logs/pr-threads/22730-human-1041.md`; fixed in `46a82c212e`.
     - `rank_failure_recovery.py:1097` (min_tokens after recompute): `logs/pr-threads/22730-human-1093.md`; fixed in `0823c4d88e`.
     - `openai_server.py` (one `[DONE]` per streamed completion): `logs/pr-threads/22730-human-3364.md`; fixed in `56766076a2`.
     - `base_worker.py` (outstanding requests vs enqueues in progress): `logs/pr-threads/22730-22731-human-base_worker-submit.md`; fixed in `800d4f7662`.
   - G #22731, chienchunhung:
     - `startup.py` (replacement checkpoint identity): `logs/pr-threads/22731-human-startup-287.md`; fixed in `a51d53139a` (E: `78f3a31ad9`).
     - `_llmapi_node_supervisor.py` (GPU by CUDA UUID, not index): `logs/pr-threads/22731-human-supervisor-1045.md`; fixed in `bfb1aad6fa`.
     - `base_worker.py:382`: `logs/pr-threads/22730-22731-human-base_worker-submit.md`; fixed in `51bfffd6f0`.
   - A #22600, brnguyen2 (2 optional nits, approved): `logs/pr-threads/22600-brnguyen2.md` (no change needed).
   The drafts were written Dec 3 against the old heads; their line numbers and verdicts hold, and the fix SHAs
   above are the ones now on the PRs.
5. One decision (30 s). H's PR body ("Behavior change with fault tolerance off") lists two fixes in main's shared
   code: the min_tokens count across a recompute (`token_ban.py`) and the thinking-budget reset (`runner.py`).
   Keep them in the stack, or ask for a split into a main PR.

C #22675 also has 8 unresolved automated-review threads posted by allisonlim-nv (Dec 5), each already answered;
resolve them if the answers are accepted.

## 3. Tracks

- Track 1 (#22506, #22507): both pushed as fast-forward merges of main: #22506 `e6a5d63f0d` (PR_Github 90732),
  #22507 `eda1b4f222` (90744, `/bot run` 16:17 PT; units 9883637 INVALID because the Nov 5 image cannot build
  Dec 10 main, so CI is the unit run). Watching both. #22507's L0 75517 failed on two tests the merge left stale:
  the harmony streamed-chat test's raw request stub lacked `json()` (main's prompt_embeds body check now calls it),
  and the merge's port of the guided-decoding second-recompute test dropped the slot re-assignment after
  `reset_for_recompute`. Test-only fix `7227d4c34e` pushed, `/bot run` posted.
- Track 2 (B, E, F, G): pushed, `/bot run` posted, automated remap threads answered and resolved, descriptions
  updated (backups in the worker's scratch).
- Track 3 (H): review fixes merged (`87a143c95e` into `5085d4020a`, then `1c0b6e14bc`), plus the FT-off fast path
  `6667eeac7c` (only rank failure recovery tracks enqueues in progress) and doc commit `e015d5f28e`. Units
  9882040: 15/16 files pass, the 16th fails only 6 tests that load Qwen3-0.6B, which the models mount lacks.
  Units 9883429: fix passes, control fails exactly the new FT-off test. Opus review findings applied before push.
- Track 4 (Lane 2): #23521 at `2f36569c43`, #23668 at `0645526e75`, L2-rejoin-io at `80eddf34a7` as draft
  [#23753](https://github.com/NVIDIA/TensorRT-LLM/pull/23753). Units 9882968 PASS (control fails as expected).
  #23753's body says the frozen rule failed 2 of 4 criteria in 9702953; it is a draft for that reason.
- Track 5 (records): 9831784 readout recorded (POST-RESUME-SLOW: SPLIT across ranks; every slowest pass is
  HOST:forward; GC ruled out; closed at its stop-loss). CHECKLIST.md, LEAD_NEEDS_USER.txt and PR_WORKER_LOG.md
  updated.

- Track 6 (backlog), turn 168: every records-only item is closed in `CHECKLIST.md`'s master ledger (POST-RESUME-SLOW,
  AUDIT-SOUNDNESS, KV1-b, PERF1, PERF2, POP-NUMA, L2-DEAD-RELEASE, L2-REJOIN, L2-FAILOVER, L2-STARTUP). Deferred
  to main/C++ follow-ups, not this stack: L2-HEALTHY-COST (-0.54% steady step, `moe_kernels.cu`), KV-SHRINK /
  KV-GROW (resize linear in bytes), the MNNVL unmap floor (9804152), AREA4-1 (main's IPC broadcast: a crashed
  rank exits before its error reaches clients). Ready patch, not in any PR: MLA order-barrier race,
  `logs/mla-fix/mla-order-barrier-fix.patch` + `REPORT.md` + `PR-description.md`.
  Dec 10 16:40 PT: CHECKLIST.md and LEAD_NEEDS_USER.txt archived with `cp` to
  `logs/archive/{CHECKLIST_FULL_DEC09,LEAD_NEEDS_USER_FULL_DEC09}.md` and rewritten as short master files; three
  more low-priority items closed (GATE-BREAKABLE-PREFILL, P2-2, KV-SHRINK-SPREAD). STATUS.md banner updated.
  RESTORE-SECOND-SLOW CLOSED, Dec 10 17:27 PT: paired job 9885716 (one rack, H `068d75395d` vs H + per-chunk
  syncs `617c2ddb4a` side by side, both arms valid, 0 failed requests) read NOT-REPRODUCED under the frozen rule
  in `logs/restore-pair.spec`: node 0's repeat staging was 0.98x on H and 1.00x with the syncs. The slow repeat is
  intermittent on H's path (2 of 3 runs without the syncs); no fix, `617c2ddb4a` stays unpushed.
  EXIT-CONNECT CLOSED, Dec 10 19:58 PT: H's L0 75510 ran all eight CPU-Generic stages (x86 and arm, where
  `test_node_supervisor.py` runs) on the first attempt, all SUCCESS; one timeout in CI (75079), none in 30 local
  runs or this build. No diagnostic pushed; `logs/exit-connect-diag.patch` stays ready.
  Reviewer-readiness audit, Dec 10 20:10 PT: all 14 PRs `MERGEABLE`, no new automated-review thread, every fix SHA
  in section 2 is on its PR head. The MLA patch (`logs/mla-fix/mla-order-barrier-fix.patch`) still applies to
  origin/main `ddf97848ee`; main has not fixed the race.
  H-FINAL-E2E (lead, 17:27 PT): H's merges since Dec 9 had only 1-GPU units, so one 4-node DeepSeek-R1 failover +
  rejoin smoke ran on exact H plus the run-only MLA fix (build 9893844, smoke 9891533, rule in
  `logs/h-final-e2e.spec`): PASS, Dec 10 22:05 PT. A single-rank crash and a whole-node loss each served 20,480
  requests with 0 failed (460 and 418 streams in flight at the kill, none failed), both rejoined, outage 2.25 s
  and 2.85 s, clean stop.

## 4. Disk cleanup (after Friday EOD, by the user)

`bash .wideep-ft-runs/claude/tools/cleanup_all_dec10.sh` is a dry run that prints every path it would delete;
`--apply` deletes, `--worktrees` and `--git-refs` also drop `../pr-worktrees/*`, measure and `refs/worker/*`.
It keeps `design/`, `evidence/`, the state files, `logs/{archive,pr-threads,mla-fix,bench-audit}/` and the
tools still in use (`ci_watch.py`, `bot_run.sh`, `push_checked.sh`, `submit_opt2.sh`, ...). It deletes
`logs/*.spec`; every spec's result is recorded in `logs/archive/CHECKLIST_FULL_DEC09.md` or `logs/CHECKLIST.md`.

## 5. Open risks

- H's `test_exit_skips_connect_in_flight` timed out once on CI's CPU runner (pipeline 75079); it passed in 30
  local runs (9829919) and in H's L0 75510. If it ever recurs, apply `logs/exit-connect-diag.patch` (test only).
- `test_modeling_v2_deepseek_default_shards.py` timed out on CPU-Generic-x86-1 in three PRs within 30 min (G,
  #23521, #23668), none of which touches it; it passed in E, B, F, H and #23753 on the same base (runner load).
- Multi-GPU stages have not run on A-H since the labels are missing; first labeled builds may surface failures
  that L0 single-GPU stages cannot.
