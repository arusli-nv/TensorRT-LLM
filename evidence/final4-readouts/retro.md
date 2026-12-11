- 2026-11-24 17:12 join-stall arm A (9321534, 4 nodes, 53 min): loss: client INVALID (load cap ended before the rejoin, needs --loss-waves) and node supervisor never started, so external_join INVALID; join-stall cause not_determined (4 s stall, vote threads). Cause: run parameters not checked against the case before submit. Fix: preflight checks load duration covers every planned event.

## 2026-11-24 19:10 build pack 9325132
- Top loss: a 4-node short build pack (4 native builds, no GPU use) was cancelled at exactly 30 min, before any build ended (~2 node-h).
- Cause: GPU-idle multi-node job vs the idle reaper; single-node builds (9301084, 37 min) survive. The rule (keep every node busy) was not applied to builds.
- Fix: native builds go as separate 1-node jobs on interactive (4 nodes/user, no wall cap); never pack GPU-idle steps into a multi-node job. Pack-launcher preflight: refuse a multi-node job whose steps are all builds.

## 2026-11-24 20:45 smoke-v8 9326348
- Top loss: the v8 smoke refused at start (4 min of one node): its test-list headers still named the old E shas after I re-pointed the spec.
- Cause: re-pointing edited the spec and job, not the lists the harness binds to a sha; no dry run before resubmit.
- Fix: after any re-point, grep every file the spec names for the old shas and run the DRY_RUN before submit (done; dry run passed all 3 vnodes).

## 2026-11-24 S1a 9326872 refused in 21 s
- Loss: one short-queue start. Cause: bench_pack.sh.v2 finds its root from BASH_SOURCE, which under sbatch is the spooled copy (/cm/local/apps); the dry run runs it in place, so it never showed.
- Fix: submit with --wrap "bash <abs path>" (9326880); fin3/v3 launcher should take its root from SLURM_SUBMIT_DIR or refuse a spooled path; the dry run should exercise the sbatch path.

## 2026-11-24 S1a 9326880 INVALID in setup
- Loss: a second short-queue start. Cause: sbatch exports the Cursor agent shell's env; PIP_CACHE_DIR (/tmp/cursor-sandbox-cache) changed the frozen wheelhouse's env fingerprint. CCACHE_DIR and CURSOR_ASKPASS_SECRET leak the same way into every job submitted from Cursor.
- Fix: tools/sbatch_clean.sh strips them and refuses if any cursor var survives; every sbatch from Cursor goes through it (S1a 9326989). Make preflight/launcher refuse a job env with cursor-sandbox paths.

## 2026-11-24 F proof 9328438 false fail-before
- Loss: one proof job, and a fail-before PASS that proved nothing. Cause: the new test failed at its setup assert on both refs; the proof accepted any failure.
- Fix: fail-before checks name the assertion that must fail (proof v2 greps pytest's '>' line); an agent's unrun test is assumed broken until a GPU run shows the intended assert.

## 2026-11-24 gate packs c33z17y
- Loss: pack A (11 nodes x 30 min, reaped) + CPU groups of C and pack B unresolved. Cause: cost table held pytest test time, not per-process wall (52-60 s/file); the smoke's forced budget cuts hid it; GPU-light shards idled GPUs.
- Fix: harness v10 (batched CPU pytest, wall costs, pack refuses GPU-idle > 20 min shards). A smoke must run one real full-size list before packs.

## 2026-11-24 S1a 9328727 setup failed in 9 min
- Loss: one 4-node start. Cause: twin_guard keyed the per-node FT install on (job name, script, REF); the earlier S1a 9327036 held that key, so the install exited 0 as a 'twin' and left no library.
- Fix: bench_pack_node.sh.v2 passes TWIN_GUARD_RUN=$SLURM_JOB_ID (reruns of a shard in judged packs would hit the same). Watchers also grep the shard srun logs for SETUP FAILED.

## 2026-11-25 S1a 9332593 refused at 21 s
- Loss: one queue wait. Cause: resubmitted from a transcript line without its env prefix (WAVE_S/STEP_S), and a stale OLDPWD into ~/.cursor tripped sbatch_clean.
- Fix: copy the exact SubmitLine plus env from the last job of that kind; sbatch_clean.sh now unsets OLDPWD itself.

## 2026-11-25 gh-space-fb 9333116 printed FAIL on 4 passing checks
- Loss: none in GPU time (read by hand). Cause: the summary regex assumed pytest prints "N passed, M deselected in"; a warning count sits in between.
- Fix: summary regexes match counts, not the whole tally line; a DRY_RUN cannot test this, so check one real pytest tally line before trusting a new verdict regex.

## 2026-11-25 S1a 9332853 reaped at 30.6 min
- Loss: 4 nodes x 31 min. Cause: I judged Lustre recovered from one single-file login-node read; four nodes loading R1 together still ran ~0.2 GB/s/node, so GPUs idled past the reaper limit.
- Fix: judge load health from the last job's per-node load time (mem logs), not a login read; no S1 resubmit until a load measurement says healthy.
- CORRECTION 11:15 (user caught it): the cause was never Lustre. The bench_pack.sh.v3 shard step had 1 CPU per node (--exact, no --cpus-per-task; sacct AllocCPUS=4); its own main arm was slow too. I blamed the environment three times without checking the step's allocation or a same-harness control arm. Fix: the step takes the node's CPUs; the node script refuses < 64 CPUs; before blaming infra, compare against a same-harness main arm and read sacct's step TRES.

## 2026-11-25 gate pack 9332525 reaped at 44 min (5th reaped multi-node gate pack)
- Loss: 42 nodes x 45 min, gate unfinished. Cause: nodes in cpu groups/final passes idle their GPUs; the reaper counts idle GPUs job-wide (46/168 for 30 min). The 11-24 13:42 "1-node gate jobs" lesson stayed a note, not a check.
- Fix: unit gates run only as 1-node interactive seq jobs; pack-shards should refuse impact-units shards in multi-node packs (next harness version).
- Enforced 11-25 11:00: pack-shards.sh.v7 refuses impact-units/fixpr shards when nodes > 1 (DRY_RUN on spec v4: refused, rc 4).

## 2026-11-25 11:30 phase blindness (S1a 9343467)
- Loss: none yet, but the 11:11->11:18 gap was read as a 7-min image pull; raw times say pull ~2.8 min, setup 270 s (4.5 min), prefetch 25 s. Cause: setup phases log only to node-local /tmp, so no breakdown existed.
- Fix: bench_pack_node.sh.v3 prints container-ready and each setup phase's seconds to the srun log and copies its install logs to <shard>/install/; bench_pack.sh.v5 uses it. Rule: read the phase breakdown of every smoke before sizing packs.

## 2026-11-25 11:58 FT-owned gate 9343752 incomplete
- Top loss: 32 min of an interactive node and the push gate's verdict; run 2 (4-GPU FT files) and the final serial/main pass never ran.
- Cause: the spec copied FORCE_BUDGET_{GPU,CPU,FINAL}_S=1200/900/1200 (smoke caps) into a gate whose own plan was 33 min critical path.
- Fix: gate specs carry no FORCE_BUDGET_*; a capped run is a smoke, never a gate verdict (resubmitted uncapped 9344296).

## 2026-11-25 21:30 RJ1/RJ2: 6 of 14 shards invalid
- Top loss: 6 R1 shards (~24 node-hours) cut at the case deadline; one VALID shard judged FAIL.
- Cause: the case start gate ignored the 750 s teardown reserve and est_min was planned, not measured; the verdict regex matched SELF_KILL only.
- Fix: gate subtracts TEARDOWN_S (fin4), est_min from RJ1/RJ2 measurements (agent 9b3b456c), SELF_(KILL|STOP); the preflight case-decision emulation now runs the real gate.

## 2026-11-25 23:55 DS tactics: FT arms never started, result said OK
- Top loss: ~2 h of the DS critical path (and 12 node-h) before learning DS + FT cannot start at e6ac.
- Cause: the DS smoke ran FT off only, and the tactics verdict accepted empty caches from launches that never served.
- Fix: the tactics verdict requires every source launch to have served; a new model's smoke includes one FT-on launch.

2026-11-26 03:40 PT: two REFs in one dev_build_test job -> the second build hit the first's CMake cache and never ran (job 9361200, ~15 min of a node). Cause: the build tree /tmp/trtllm-build is per node, keyed to the first source dir. Fix: one REF per job (as #22506 did with separate before/after jobs).

2026-11-26 10:05 PT: judged packs done (R1 26/26, DS 25/26). Top loss of the pack phase: RJ3 lost a shard to a pyxis start failure and RJ1/RJ2 to budgets (fixed). Cause of the one real FAIL: a design premise (split fixed without rebalance) never tested with 2 pool groups. Fix: a 2-pool-group resize unit test joins the FT test set.
2026-11-26 10:55 PT: shard_verdict.py.v2 ignores kind=relaunch cases, so a relaunch cut at its deadline still gave VALID (R1.R.hang.online). Cause: verdict loops filter on std_bench/restart kinds only. Fix: next verdict version judges every case's finished state; until then the doc reports that shard as partial.
- 2026-11-26 ftcost-nsys 9371789: top loss 4 nodes x 24 min; cause: the nsys session stop on a traced R1 rank at c128 was never rehearsed (decode-bisect's GIL-stall class recurred ~45 s after stop); fix: a 1-case capture-and-continue check (capture, then >= 120 s of serving with no hang) as the in-job first gate before any multi-case probe.
- 2026-11-26 19:00 build 9375722: top loss = a 6-min failed build + resubmit; cause = GIT_INDEX_FILE exported in the lead shell by temp-index commit plumbing, inherited by sbatch; fix = sbatch_clean.sh unsets git plumbing vars (check, not note).
2026-11-27 GSM pack 9383156 (24 nodes x 1 h) all INVALID: every request HTTP 400 (logprobs + one-model MTP). Cause: the GSM client was last proven on an older base; the dry run and preflight never send a real request. Fix: gsm8k_pass.py.v5 fallback; next harness: the 1-node smoke of the exact case (rule) also for accuracy kinds.
2026-11-27 DS-FINAL 9377775 cancelled during the serial in-job verdict step (1 node idle 30 min). Cause: verdicts run inside the allocation. Fix: launcher releases every node before the verdicts (next harness).
2026-11-27 GSM2 9384457 (24 n x 80 min) INVALID again: the fallback fix was checked only against a stub, not against the verdict's fault-line rule. Fix: judge a harness fix by running shard_verdict on a recorded case dir (or the smoke) before a pack.
- removal check moved to tools/ (a new file in tools/final breaks the fin4 pin check: OFFAB dry run REFUSE 10:52)
- 2026-11-27 DSPROBE: top loss = chat arms refused + DSPROBE2's control model path wrong (users/arusli/src/common); cause = a Qwen3-only self-check and an unchecked path in gen.py; fix = self-check from the model's own template (v7), gen.py asserts the path exists.
- 2026-11-27 HEALTHY-TIGHT/DSPROBE2: top loss = last launch of 2 of 4 shards (HT) and 2nd arm of all 4 shards (DSPROBE2) never ran; cause = per-case minute estimates below the real launch time (HT est 3/4 of PMIN; DP2 min=16 vs ~25 real); fix = estimate from the measured launch time of the same model/config in the latest pack, never scaled down.
- 2026-11-27 GSM-DSCHAT: top loss = the rejoin-key harness bug cost a manual re-judge again (2nd pack); cause = fixed only in a scratch copy for 9385614, never in the pinned harness; fix = any re-run harness set (fin4g) carries the readout fix; until then every node_windows pack gets verdicts-rejudged.txt the same way.
- 2026-11-27 22:45 dev-stackfg 9400268: top loss = a 1-node verify job held a short slot and a 16-node pack ~20 min; cause = 1-node jobs submitted to short; fix = sbatch_clean.sh refuses -q short with 1 node (check, not note); 1-node work goes on -q interactive.
- 2026-11-27 23:20 fix2b (3b45acf53a) DROPPED by the one-shot rule: dev-final2a 9400921 gtest moeLoadBalancerTest 37 PASSED, pytest 131 passed / 6 failed: every test_spare_slots_unbacked_while_loading variant, ('peak', 35653632, 27789312) > 6 MiB tolerance: per-size scratch adds ~7.5 MiB peak. final2 = b286618dd9 + NVFP4 test fix + Fix B on freeze-final3's native tree (no rebuild); c30-build-final2b 9401030 cancelled.
- 2026-11-28 RT-SMOKE 9403685: loss = the smoke ran no case (harness case check rejected a crash-only line with join=external); cause = the cut-down changed the line's structure and no offline check runs task.sh's case rules; fix = cut-downs keep the full line's kill structure (first crash + node loss); next pack launcher: run the case-rule check at preflight.
- 2026-11-28 RT-SMOKE 9404231: loss = 2 min + a resubmit; cause = relative --install-env path (compute nodes run from another cwd); fix = always pass $PWD-absolute paths; launcher preflight should refuse a relative --install-env.
- 2026-11-28 GSM-S 9403606: top loss = third manual re-judge for the node_windows rejoin key, plus R1.G.0's FT case skipped for time (a 4-node, ~100 min re-run); cause = the fix was never carried into a pinned harness (no re-run harness set was cut), and slot 0's two-case shard had no time margin in the 100-min job; fix = carry the readout fix into the next harness set before any node_windows pack, and check the per-shard time margin at preflight.
- 9410774: my smoke.sh bug ($(spin) waited on the backgrounded python's stdout); cost 20 min of 1 interactive node.
- HANGPROBE4 9411316: submitted without WAVE_S/STEP_S (launcher refused in 21 s); fix: always the final2 submit env WAVE_S=21 STEP_S=0.033.
- hero agent d4493512 ran rm -f on 2 of its own /tmp symlinks (rule break, no data); scratch /tmp/tmp.8wxatkFP44 (~2.3 GB) left for the node to reclaim. Fix: repeat the never-rm line at the top of every brief, including scratch symlinks.
- 2026-11-28 12:15 HP4 9411359 capture: top loss = the culprit rank's core (truncated) and 8 of 12 cores (none written). Cause: 2 s size-stable check; dumping rank 0 ended the deployment mid-dump. Fix: stall_watch v3j (wait for process end or 10 s stable; never dump rank 0); also smoke-test a multi-rank dump, not one process.
- 2026-11-28 12:55 WAVEA2 c void: top loss = 3 DS launches (~40 min, 4 n) measured fence vs fence. Cause: the arm builder removed SYNC_PROTOCOL=fence but not FORCE_CFT=0, and the planned validity readout (sentinel logged on every auto rank) was never written, so shard_verdict said VALID. Fix: a pack's declared validity readout must exist and be pinned at generation (preflight check); arm diffs asserted on the effective env, not one token. Also: re-read a pack's own prereg before choosing a default (hero smoke = not plotted).
- 2026-11-28 bugbot pass: top loss = review ran on the stale checkout tree (4 of 5 findings did not apply); cause = the checkout sits on a Nov-11 wip branch and 'branch changes' means its tree; fix = review briefs name the SHA (3306c2bc75 or PR tips) and a worktree (/tmp/arusli-lead/final2).

## 2026-11-28 22:30 overnight packs (INFLIGHT 9419977)
- Top loss: R1 INFLIGHT shard (4 n x 70 min) void; DS re-run cancelled. Cause: operator_watch ran only the first rejoin trigger line per case (no case had ever had 2+ operator windows); the selftest drove the client against stubs, never the launcher's watcher. Fix: launcher v21 one step per line + stub selftest of operator_watch; new case shapes get a launcher-level stub run before GPU.
- Second: W1 P1 shards client-bound but marked VALID (shard_verdict ignored client_cpu). Fix: verdict v6 folds client_cpu; audit_pack_invariants.py after every pack in the watcher.

## 2026-11-29 02:35 MTPR pack
- Top loss: MTPR 9421580 (8 nodes, 1:09) is incomplete by rule: shard_verdict v6 requires the MTP force env, which the pack's whole point (mtp_force=0) removes.
- Cause: the dry run and preflight check the launch lines, never the verdict against the case kind they create.
- Fix: before a pack with a new case kind, run shard_verdict on a stub case dir of that kind (a preflight check, not a note).

## 2026-11-29 04:55 overnight gap plan (P1-P4) closed
- Top loss: of the final4 sharded packs, 4 P1S shards and both MTPR shards were voided, and the P1S R1 modes left incomplete, by validity rules never exercised before data (warmup heartbeats in client_cpu_procs; the MTP force-env check); KVREUSE hit main's MLA race on all arms.
- Cause: pass/validity rules were reviewed as text, never run against a stub of each new case kind and run phase.
- Fix: preflight runs every declared validity readout and the shard verdict on a stub case per new case kind and phase (warmup included) and prints what each would judge.
