# Milestone Retro

## 2026-12-04 09:15 PT: the 2.3 s online copy traced to one slow node
- Top loss: two more stamps written ahead of `date` (09:21 and 09:26 at 09:14), one turn after the retro note
  that should have stopped it. Cause: a note is not a check; I again estimated the time from elapsed work.
- Fix: `logs/scoreboard.sh` counts today's stamps later than now in every file the worker writes (probe: 2 of 2
  future stamps caught, 0 false); fix any count above 0 before the turn ends.

## 2026-12-04 08:55 PT: eight pairs restored; doc and talk phase claims follow the median charts
- Top loss: three judge rounds (08:45, 08:47, 08:51) on two disputes. The judge kept asking for wording that
  values_check bans, and it read my own 08:17 note ("9600103 is out by the rule") as authority against the lead's
  n=8. Cause: my notes stated a contested exclusion as settled, and the first rebuttals lacked the decisive
  evidence (the accepted doc's term at `DESIGN_DOC.md:161`; dropping a slow fault-tolerant arm biases the cost down).
- Second: five log headings were stamped 1 to 3 min ahead of `date`. Cause: I estimated the time. Fix: stamp only
  from a `date` printed in the same batch.
- Fix: in any file the judge reads, an open decision is written as a question, never as settled; a rebuttal
  cites the accepted precedent and the user rule's file:line on the first try.

## 2026-12-04 08:32 PT: R1 online n=8, switch 2 on n=3 medians, 9600103 out
- Top loss: I folded 9600103 although its 03_C broke from its siblings' step-time profile, my own 07:45 rule, then
  unfolded it and redid the doc, the talk, the deck and a judge run (about 10 min). Cause: I weighed "no post-hoc
  exclusion" over a rule fixed before the data, and the rule lived in this file, not in a check.
- Second: the lead's rebuild ran at 08:00 and copied defective chart inputs into design/data (restored from backup).
  Cause: no comparison against the verified medians before a write into live inputs. Slip: one `sleep 45` poll.
- Fix: `tools/stall_check.py` prints FAULTY and exits 1 when a case's post-burst time is more than 1.5% off its
  siblings' median (9591468 15%, 9600103 2.3%, clean runs at most 0.7%); chart rebuilds run against a scratch DATA
  first and diff the bars against `bd_pooled_n3_check.md` before any copy.

## 2026-12-04 07:45 PT: corrupted 9591468 replaced, 9599242 folded, degraded chart synced
- Top loss: r99 kept a stalled run's +18.3% pair and disclosed it, so the lead had to order the rerun twice (07:09 and
  07:24). Cause: I treated "method fixed before data" as outranking "replace faulty runs cleanly" (`USER_VALUES.md:41`).
  Fix: an arm whose step-time profile breaks from every sibling arm on the same nodes is faulty; rerun it at once.
- Second loss: a figure preview read in the same tool batch as its render showed the previous image. Fix: read a
  rendered file only after the render command returns, from a fresh path.

## 2026-12-04 07:20 PT: switches 1 and 5 applied, doc table promoted, two talk WORSE verdicts fixed
- Top loss: two judge cycles of about 4 minutes each on talk.py.
  - The first rewrite dropped the line-span explanation and swapped a sourced GSM8K bound for "no measurable effect".
  - The second kept "at most 0.7%" at 128 per GPU, which fails if the slow outlier run is dropped.
  - Separately, the switch 5 text planned at 05:26 was stale at render time. Viewing the render caught it.
- Cause: bounds were checked only against the method's own numbers, not against the outlier treatment the notes
  themselves describe. `fig_rejoin_pause_final()` rewrites its data CSVs from every readout (`appendix_data()`), so a
  text planned against the old CSV goes stale on render.
- Fix: a scoreboard line flags appendix figures older than their design/data CSV (1 now: fig_degraded_final, whose
  CSV the 07:05 render rewrote). Before judging, each stated bound is checked with every disclosed outlier both in
  and out, and the text uses the bound that holds both ways.

## 2026-12-04 06:34 PT: scaling commit corrected, switch 3 landed, R1 off healthy cost at n=8
- Top loss: the scale chart and switch 3 quoted the scaling driver's kill to commit (2.75 / 2.03 / 1.55 s), 0.2-0.6 s
  above the readout's 2.16 / 1.61 / 1.33 s. Reviewer 7fbd6bac caught it before anything shipped.
- Cause: 9591514 never got a readout_failover.py pass, so its numbers came from the driver's own summary, and
  nothing flagged the missing readout.
- Fix: a scoreboard line counts finished, non-smoke final-build failover jobs with no readout CSV (0 now; a
  renamed-path test flags all 28), and the scale chart reads the readout CSVs directly.

## 2026-12-04 06:03 PT: n=3 failover pooling, R1 offline healthy cost at n=8, MORNING_DRAFT
- Top loss: banned threshold and older-build wording sat in the promoted design doc (7 lines) and in the notes
  proposal I called verified in r96; the lead had to flag the proposal.
- Cause: verification checked numbers against sources and style against the judge, never against USER_VALUES.md.
- Fix: logs/values_check.sh greps USER_VALUES.md:43-44 phrasing and is a scoreboard line every turn; r98 brings
  its count to 0 through doc-proposals #26.

## 2026-12-03 02:05 PT: final-build readouts, judge talk-1203-0132 closed
- Top loss: notes v1 had 0 of 38 slides drafted 30 minutes before its 02:30 gate.
- Cause: the turn ran short items (audits, readouts, rewording) serially before starting the longest-path work.
- Fix: at the top of each turn, start the agents for the deliverable with the longest critical path first.

## 2026-12-03 00:57 PT: claims audits 1 and 3 closed, first judge round
- Top loss: 9 judge WORSE hunks on talk and doc; 4 of them were judge misreads, each costing a verify-and-rebut cycle.
- Cause: the text gave a number without its mechanism (one capture pass of two) or relied on a fact stated
  elsewhere (same nodes), so a careful reader filled the gap wrongly.
- Fix: every changed number states its mechanism in the same note; rebuttals cite file:line in pptx-changes.md.

## 2026-11-29 17:48 PST — Final Blog, Slide-Ready Figures & PR Merge-Readiness Pass
- **Top loss:** First rebuild pass drifted on 6 chart/prose details (1 s midpoint vs. outer-bound recovery ranges, `fig10` background 1 s bars restored during smoothing fix, `fig12` paired-run count wording) because figures and prose ran in parallel before locking exact CSV definitions.
- **Cause:** Two parallel writers edited figures and prose from slightly different readings of `failover.v2.csv`, `r1_join_series.csv`, and `p1s_healthy.csv`.
- **Fix:** Ran blind Opus visual QA + blind GPT fact-check, then synchronized figures and prose in one atomic pass and directly inspected every regenerated PNG (catching and stripping `fig10`'s restored bars before closing).

## 2026-11-30 00:55 PST — Post-MVP Optimization Sprint (`wide-ep-ft/opt-v1`) & Paired GB200 Benchmarks
- **Top loss:** Four early paired-benchmark attempts (`9443431`–`9444347`) failed in minutes before measuring because the reusable `measure` worktree build lacked `python -m pip install -e . --no-deps` inside the container (`bin/trtllm-serve` vs. `PYTHONPATH` mismatch) and the first steady-state driver used 1 client process at `c=2048` (client CPU saturation).
- **Cause:** Skipped a 1-arm smoke check of the exact sbatch launch script and copied single-client benchmark flags instead of reusing the 4-client sharded pattern from `p1s`.
- **Fix:** Added explicit editable-install + `PYTHONPATH` parity verification and 4-parallel-client sharding at `c=2048`; all subsequent 4-node GB200 runs (`9445092`, `9445093`, `9447232`, `9448353`) succeeded cleanly with 0 errors and tight ABCA brackets.

- 2026-12-01 9488352: top loss = 128 req/GPU missing from the final ABBAs; cause = LOADS=4,128 inside sbatch --export (comma splits); fix = list-valued vars via the environment; add an echo of LOADS to the ABBA header once tools/ unfreeze.

- 2026-12-01 9489358: top loss = 3 M3.1 ABBAs failed health wait; cause = per-model seed fix applied to the matrix harness only; fix = same seed + 3000 s wait in the ABBA harness; after a harness fix, grep every sibling harness for the same path.
- 2026-12-01 REQ-26 pack (9505857/58): top loss = 1 of 24 rejoins (M3.1 offline node 3rd cycle); cause = the other cells' server sruns SIGKILLed when the first concurrent cell finished its cleanup (mechanism unproven); fix = until found, end every cell of a multi-cell job together (cells wait for all before stop_server).
- 2026-12-01 final pass: top loss = user found layout/meaning issues (Fig 2 dead space, Fig 8 host RAM dropped) I missed; cause = checked figures against red-team lists and thumbnails, not full-size stranger read; fix = full-size per-figure check (memory named, dead space, misread marks, simplicity vs refs) before reporting.
- 2026-12-02 #22600 P0 (9548548, 9548896): top loss = the "fails without it" control ran twice and the first reply draft overstated 6 claims; cause = the control package imported the measure tree (cwd first on sys.path) and lacked the root's siblings (triton_kernels), and replies were drafted before the independent review; fix = controls mirror every top-level entry, run from the tests cwd and print the imported path plus a marker first (tools/pr22600_review_ctl.sh); run the fresh reviewer on reply texts before they are final.
- 2026-12-02 teardown: top loss = EPLB host weights left in /dev/shm on up to 269 nodes; cause = `bash -c 'pkill -f "serve.py..."; rm ...'` matches its own command line and kills itself before the rm; fix = bracket patterns (`[s]erve.py`) in all 10 launchers, and a readout check that the cleanup step ends COMPLETED, not "Killed".
- 2026-12-02 merge plan: top loss = two wrong CI states nearly went into the plan (#22507 "passed Dec 1", B-D and G "passed"; the latest runs were FAILURE and UNSTABLE); cause = verdicts carried in the summary from partial reads of bot comment tails; fix = tools/merge_state.sh prints each PR's latest bot verdict with its PT time, merge state and conflicts with main, run before every merge-plan update.
- 2026-12-02 22:08 GPU refill: top loss = the GPUs sat idle for the whole previous turn and two background agents' results never arrived; cause = the turn ended with only background agents running and no job queued, and agents die with the turn; fix = logs/gpu-queue.md read at every turn start, analyses as blocking parallel agents inside the turn, and a smoke gate that checks results (client_rc, failed, every commit and rejoin), not that files exist.
- 2026-12-02 22:36 optimization code: top loss = three of six agent-reported numbers went into gpu-queue.md with no raw source, and one was wrong (58,500 identical placements; the re-run gives 52,628); cause = agent results exist only inside the turn, and the summary keeps my digest of them, not the source; fix = every agent brief asks for each number with the command or file:line that produces it, and a number goes into a state file only with that pointer (re-run or opened first).

## 2026-12-03 00:15 readout reviewed
- Top loss avoided: the readout's printed medians mixed crash, node and hang faults (r1_none "2.967 s" was a node
  value), and its failover pick was time-only, so a few ms of clock skew could have taken the next fault's failover.
- Cause: the brief named the metrics but not the grouping key or an identity check on the transaction.
- Fix: a readout brief names the grouping key and what ties each event to its fault (here the signalled ranks);
  the script now exits 1 when a fault has no matching transaction.

## 2026-12-02 23:46 claims audits applied
- Top loss avoided, not suffered: 3 of about 20 audit corrections were wrong (a stall-inflated 88.3 s, n > 1 as a
  failing example, "no cost split") and would have replaced one wrong sentence with another.
- Cause: the audits are agent output; their "corrected sentence" carries the same unverified evidence.
- Fix: verify each row's cited file:line before applying it, and record the check next to the row (done in
  pptx-changes.md and the audits' status sections).

## 2026-12-02 23:25 submits
- Top loss: a matrix job submitted without AFTER_SHA (would have run the measure HEAD, without the MLA fix) and a unit job that failed at install after a full queue wait.
- Cause: a default that silently picks a wrong commit; a new harness sent with its full test list before a one-file smoke.
- Fix: opt2_lib.sh refuses a run without AFTER_SHA once the freeze lifts; new harnesses get a one-file smoke first.
- 2026-12-04 16:08 PT: loss: told the user "all eleven PRs can merge cleanly" (only no git conflicts) and "a push voids approvals" (false here: approvals survive commits, e.g. #22506 11-25). Cause: reported a field without checking what it means. Fix: every PR status statement comes from tools/pr_status.sh (mergeStateStatus, required checks, labels, open threads with authors); never say "can merge" unless merge_now=CLEAN.
- 2026-12-06 22:41 PT turn 64: loss: 2 extra OBS2 unit jobs. Cause: E-tree unit proof assumed valid on H; G's test hooked open_store, which the fix skips. Fix: grep the target tree's tests for monkeypatches of the changed calls before a cross-PR carry.
- 2026-12-07 00:35 PT turn 66: loss: KV1-b GPU job 9698594's failure-generation verdict is ambiguous (+5.5 GiB one-time PyTorch growth, already documented by 73a313b265). Cause: froze a memory rule without checking the branch history for that quantity. Fix: `git log --grep=<quantity>` before freezing any memory or timing rule, and fold the known effects into it.
- 2026-12-07 01:00 PT turn 67: loss: 3.2 min `git worktree add` (23.8 k files on Lustre). Cause: a new worktree for Python-only work. Fix: reuse `../pr-worktrees/L2-rejoin-io` for all L2 Python tracks; move it with `git checkout`.
- 2026-12-07 02:15 PT turn 68: loss: 2 unit jobs + 2 commits on a false breaker P2 (catalog order). Cause: acted on an agent claim without reading the cited code. Fix: read every cited line before acting on a finding; check a new test's precondition on the login node when its module needs no torch.
- 2026-12-07 02:30 PT turn 68 follow-up: loss: edit+revert on a false prose finding. Cause: edited from the agent's wording before reading the sentence's parallel clause. Fix: read whole sentences and neighbors before acting on prose findings.
- 2026-12-07 02:50 PT turn 68 follow-up: loss: L2 GPU rule failed on a budget the fix cannot meet. Cause: the 120 s bound came from probe I/O + 20 s, ignoring the 50-100 s weight population in the control's own metrics. Fix: bound only the targeted phase, read from the control's phase metrics, before freezing.
- 2026-12-07 03:20 PT turn 69: loss: none measured; risk: a stale PERF1 probe plan written before L2 changed the replacement's I/O. Fix: re-derive each probe's question from the newest run's data before spending GPU on it.
- 2026-12-07 03:22 PT turn 69: loss: probe rule's literal CONFIRMED was misleading (one unaligned together sample). Cause: no magnitude check (copy GB/s vs population's 0.5 GB/s) and unaligned concurrent phases. Fix: add a magnitude gate to every probe rule; align concurrent phases with a barrier.
- 2026-12-07 03:40 PT turn 70: loss: none measured. Kept: answered the POP-NUMA stack question with /proc wchan instead of installing py-spy (absent from the image, would need ptrace). Rule: check /proc before adding a profiler.
- 2026-12-07 04:10 PT turn 71: loss: 3 pre-commit rounds on a wrapped docstring summary (D205). Cause: a two-line summary. Fix: one-line summaries; run 'pre-commit run ruff --files' before committing.
- 2026-12-07 04:25 PT turn 71: loss: units job 9706611 on a commit the review then superseded. Cause: units submitted in parallel with the breaker review. Fix: for behavioral fixes, review first, then units.
- 2026-12-07 04:15 PT turn 72: loss: one tool call (rg -h is help here; use -I). Kept: per-rank phase lines already decompose failover; read them before any failover probe.
- 2026-12-08 19:52 PT turn 140: loss: gate-4 9796551 refused at preflight in 20 s and nobody saw it for the rest of turn 139, so the proof started ~6 min late and turn 139 logged it as RUNNING. Cause: the run-only commit was rebuilt on bare 5bd71e1de9 without the MLA cherry-pick, and the MLA check ran only inside the job. Fix: tools/submit_opt2.sh runs the same check (tools/mla_fix_check.sh) before sbatch; after any submit, read the job's first .out lines once it is RUNNING before writing its state.
- 2026-12-08 21:29 PT turn 141: loss: a 96-min gate (9796819) whose offline bar was set from 9789114's arm medians, and those medians were confounded by failure position (b,a,b,a gave locking the slow failure 3). Cause: the bars compared arm medians across different failure positions, not paired positions. Fix: a probe that sets a later gate's bar alternates arms so that each failure position is measured under both arms (or reports per-position values), and the bar is per position.
- 2026-12-08 21:37 PT turn 142: loss: four PERF2 jobs whose arms shared processes, so copy history leaked across arms (found only now). Cause: arms balanced over victim/source node but not over each process's copy history. Fix: when an effect can depend on process state, each arm gets its own processes (one arm per job or per node), stated in the spec.
- 2026-12-08 23:30 PT turn 145: loss: a 50-min probe (9801171) whose per-chunk syncs may have removed the effect it measured, so NOT-REPLICATED can't tell 'intermittent' from 'syncs fix it'. Cause: phases split with stream.synchronize, judged harmless by reasoning. Fix: split phases with CUDA events or sync-free timestamps; when a hook must perturb, alternate hooked and unhooked failures in the same job as the control.
- 2026-12-08 23:48 PT turn 148: loss: a harness metric (rejoin_pause_s) silently None in half the cycles across many runs, so medians were quoted from 1-2 values. Cause: it keyed on a sub-second state seen only by polling. Fix: phase boundaries come from the authority's own transaction timestamps (began/ready/ended_unix_ms), never from polled state transitions; a None in a CYCLE field is flagged in the readout.
- 2026-12-09 03:46 PT turn 153: loss: three timestamps written ahead of the clock in two turns, each needing a correction pass. Cause: planned times typed into notes instead of the clock's. Fix: every written time comes from a `date` output in the same or previous tool call; run `date` first when none is at hand.
- 2026-12-09 04:18 PT turn 153: loss: ~2.5 h of units, two reviews and a probe build for L2-DEAD-RELEASE, then a 26-min proof that showed a driver lock in the first arm-b failure. Cause: the design review named the lock as the one open GPU-only unknown, and I went to units and the proof spec instead of probing it. Fix: an open GPU-only unknown named by a review is settled first by the smallest probe (here two threads: a blocked release plus an unmap), before any units or proof spec.
- 2026-12-09 04:24 PT turn 154: loss: a second 4-node job (9814349) for a log-only probe that could have ridden 9814268 (same base, same cell). Cause: froze the delay probe without checking the checklist's waiting ride-along leads. Fix: before any probe commit, grep CHECKLIST for 'rides'/'next probe commit'/'fits as extra' and fold the log-only, non-perturbing ones in.
- Dec 9 05:45: time written ahead of date twice more (05:43 for 05:42, 05:47 for 05:45). Cause: entries written in the same tool batch as date, so the minute is guessed. Fix: run date first, write the time only from its output.
- Dec 9 06:04: a moved call also moves its log lines, which harness readouts parse (red-team ee25927a). Fix: grep tools/ for every log string a change moves or reorders, before review.
- Dec 9 06:12: the draft arm order b,a,a,b,... confounded arm with node (node 2 never got the fix); caught by review 5070c7e3. Fix: map arms onto the victim rotation (node x arm table) before any per-failure-arm spec goes to review.
- Dec 9 07:01: L0 failure names are not on GitHub (blossom-ci gives counts only). Read them with: curl -sS -L -m 55 'http://tensorrt-llm.tensorrt-llm-ci-report.sc2-paas.nvidia.com/api/job/LLM/main/L0_MergeRequest_PR/<pipeline>?partial_view=1' (failed_tests entries: s_test_name, s_short_error_msg, s_stage_name); save under logs/pr-triage/.
- Dec 9 07:04: time written ahead of date again (07:06 and 07:05 for 07:04), because the entry was a heredoc in the same command as date. Fix, mechanical: entries carry the literal token NOW, replaced from date's output in the same command (sed -i on the appended line is an edit of an untracked log, allowed).
- Dec 9 07:44 turn 162 (L2-join-in-loop PASS, 9819659): loss: the job-end watcher ran the readout on the run dir, not `r1_offline/`, so the verdict needed a second call; small, but on a 25-min watch. Cause: I typed the path from memory, not from the tool's usage line. Fix: a watcher that runs a readout copies the exact usage line from the tool's docstring.
- Dec 9 08:00 (#23668): loss: the PR first claimed "no longer wait" while a 38-93 ms wait for the last replacement remained in the handle exchange (found by anomaly scan a54a831e, after the PR opened). Cause: the pass rule and the break-it review looked at one collective (the gather) and at totals. Fix: a wait-removal spec lists every joiner-survivor collective and reports each one's per-rank wait.
- Dec 9 09:43 (FLAKY3, H L0 75044): loss: one units job (13 min) with a vacuous fix; the first spy asserted 'pidfd in closed', which Popen's own close of its exec-error pipe satisfies on the same fd number. Cause: the check matched a number, the same mistake as the fstat it replaced. Fix: a descriptor check tracks the objects still open (discard on close) and never matches bare numbers; the control lane (fix minus the product line) stays mandatory, as it caught this.
- Dec 9 10:25 (EXIT-CONNECT): loss: the stop-loss's last probe (9830380) was invalid, because tensorrt_llm needs libcuda.so.1 and the GPU-less cpu partition lacks it. Cause: no smoke on a node type new to the probe. Fix: a new partition or node type gets a container import smoke before any probe there.
- 2026-12-10 15:00 PT finalize turn: loss: 4 /bot run comments (B, E, F, G) dropped, ~25 min of CI start lost. Cause: posted seconds after the pushes; Blossom-CI's auth step times out on UNKNOWN mergeability (run 48663865536, exit 255). Fix: tools/bot_run.sh waits for mergeable != UNKNOWN before posting; every /bot run goes through it.
- 2026-12-10 15:09 PT: the 15:00 re-posts, made in parallel, got 2 of 4 refused ('Job re-run not allowed', runs 48668144458/48668144134); sequential re-posts at 15:06-15:08 passed. Fix: post /bot run only through tools/bot_run.sh, one PR after another (it loops sequentially), never in a parallel shell loop.
- 2026-12-10 15:45 PT: loss: DCO "could not be evaluated" on H, #23521, #23668, #23753 after the push; only a user click clears it. Cause: H's PR went from 250 to 263 commits (stacked A-G plus review merges), past the DCO app's 250-commit REST page. Fix: before pushing a stacked PR, count `git rev-list --count <base>..<head>`; over 250, list the DCO re-run for the user in the same turn.
- 2026-12-10 16:45 PT finalize turn 169: loss: none measured; the new 8-node paired wrapper could not be smoked within the turn. Cause: one-turn budget. Fix: reuse opt2_lib.sh unchanged + readout replayed on 9799798/9801171 + Traceback watcher; first thing next turn: check both arms reached DEPLOYMENT.
- 2026-12-10 20:04 PT finalize turn 177: loss: the lead's 17:27 items (H 4-node smoke, review sweep, readiness audit) waited ~2.5 h. Cause: turns opened at the directive entry the prompt named, not the newest heading. Fix: open every turn with the newest LEAD_TO_PR_WORKER.md heading. Also: measure's HEAD (5bd71e1de9 history) and its .so (C3 C++) can differ from the commit under test; check a type name in the .so before an "exact commit" GPU claim.
