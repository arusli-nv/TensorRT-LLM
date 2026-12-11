# Personal Cold-Start, Full-Context & Agentic Playbook — Wide-EP Fault Tolerance (Dec 11, 2026)

*Author: Andrew Rusli (`arusli@nvidia.com`). Complete, self-contained personal continuity & lessons manual designed so you (or a fresh coding agent on a completely blank cluster with zero local files) can cold-start in minutes and immediately operate at Day-40 efficiency without repeating a single mistake from Nov 3–Dec 11, 2026.*

*Permanent copies: (1) download `~/TRANSFER_CONTEXT.md` directly, (2) Cursor personal store, (3) GitHub fork branch `arusli-nv/TensorRT-LLM@wide-ep-ft/handoff-archive`, (4) inside `~/wideep_ft_transfer_2026-12-11.tar.gz`.*

---

## 1. Cold-Start From Zero on a Blank Cluster (Copy-Paste)

```bash
# 1. Clone NVIDIA/TensorRT-LLM and wire your fork safely (NEVER push to NVIDIA origin!)
git clone git@github.com:NVIDIA/TensorRT-LLM.git
cd TensorRT-LLM
git remote set-url --push origin no_push
git remote add fork git@github.com:arusli-nv/TensorRT-LLM.git

# 2. Lustre-friendly git config (prevents multi-minute uid-0 index stat stalls)
git config core.checkStat minimal
git config fetch.prune true

# 3. Fetch active branches + the complete handoff archive (docs, CSVs, SVGs, patches, agent scripts, skills)
git fetch fork wide-ep-ft/handoff-archive wide-ep-ft/H-follow-ups wide-ep-ft/follow-ups-all fix/mla-order-barrier-race

# 4. Extract the full archive locally (no need to checkout the orphan branch)
mkdir -p .wideep-ft-handoff
git archive fork/wide-ep-ft/handoff-archive | tar -C .wideep-ft-handoff -xf -
ls -la .wideep-ft-handoff
# Contains: HANDOFF_WIDEEP_FT.md, TRANSFER_CONTEXT.md, PRODUCTION_ARCHITECTURE_TRUTH.md,
# DESIGN.md, DESIGN_DOC.md, evidence/, design-data/, arch-diagrams/, pr-threads/,
# patches/, design-scripts/, skills/, agent-setup/ (permissions.json, USER_VALUES.md, retro.md, workers)

# 5. Check out the full stack (H + perf follow-ups + parameterized failover benchmark harness)
git checkout -b work/wide-ep-ft fork/wide-ep-ft/follow-ups-all

# 6. Restore custom skills & Cursor Auto-review permissions on the new cluster
mkdir -p .claude/skills .cursor
cp -a .wideep-ft-handoff/skills/* .claude/skills/
cp .wideep-ft-handoff/agent-setup/permissions.json .cursor/permissions.json

# 7. Restore binary decks & formatted docx from your tarball (after scp from laptop/Drive)
# tar -xzf wideep_ft_transfer_2026-12-11.tar.gz
```

### Container, Build, & Run on Any GB200/GB300 NVL72 Slurm Cluster
1. **Container image:** Always match the `devel` image to the base commit (on `678cdbf0ee` we used `nvcr.io/nvidia/tensorrt-llm/devel:1.4.0rc3.dev202611050315`; **move the image with every rebase**!).
2. **Required hardware/driver mounts & Slurm flags on NVL72:**
   - `/dev/nvidia-caps-imex-channels` (MNNVL / IMEX; required for cross-node NVLink)
   - `/dev/gdrdrv` + `export ENROOT_ALLOW_DEV=yes` (GDRCopy under R580+ CDMM when online EPLB writes GPU weights from host threads)
   - `--segment=<N>` on every multi-node Slurm job (`SwitchType=switch/nvidia_imex` — one IMEX channel per job; without `--segment=<N>`, MNNVL fails across NVL72 domains!)
   - `/dev/shm` sized for host expert backups (~92 GiB/node for R1 off/offline ring; ~366 GiB/node for R1 online EPLB; e.g. `tmpfs:/dev/shm:size=640G`)
   - Transparent HugePages: `cat /sys/kernel/mm/transparent_hugepage/enabled` must be `madvise` or `always` (never `never`, else `madvise(MADV_HUGEPAGE)` fails)
   - NUMA binding if GPU memory is exposed as OS NUMA nodes (CDMM off): `numactl -m 0,1 <cmd>` so host allocations don't spill into HBM
3. **Run the built-in multi-node failover benchmark** (PR `#23828`, `examples/wide_ep/fault_tolerance/`):
   ```bash
   sbatch -N 4 --gpus-per-node=4 --segment=4 --time=01:30:00 \
     --export=ALL,CONTAINER_IMAGE=/path/to/trtllm.sqsh,MODEL_DIR=/path/to/DeepSeek-R1-FP4 \
     examples/wide_ep/fault_tolerance/run_slurm_failover.sh
   ```
   - 1-kill smoke: append `,EXTRA_DRIVER_ARGS="--kinds crash,node --kills 1 --settle-s 60 --cycle-s 300"`
   - Open-loop cascading stress: append `,MODE=openloop`
4. **Build & Python environment discipline:**
   - Freeze code → review → **ONE** C++ build (`cmake --build cpp/build_RelWithDebInfo` or `python3 scripts/build_wheel.py`) → measure; batch C++ fixes into the next single build.
   - Always `export PYTHONNOUSERSITE=1` inside containers so login-node `~/.local` packages never shadow container wheels.
   - Always `cd` out of repo root before running `python3 -m` / `pytest` against an installed wheel (Python puts CWD ahead of `PYTHONPATH`, silently importing stale `.so` files!).
   - Verify container imports (`fmha_sm100*`, `tensorrt_llm._wide_ep_fault_tolerance`) and `.so` symbol parity on node 0 before starting multi-node servers.
   - Pin autotuner tactics (`TLLM_AUTOTUNER_CACHE_PATH=/path/to/tactics.json`) for every performance comparison.
   - Set `ccache`, `XDG_CACHE_HOME`, `HF_HOME`, `TRTLLM_CACHE_DIR` to fast writable cache paths.

---

## 2. Exact GitHub & Off-Cluster Map (Verified Dec 11, 2026)

### Open PRs on `NVIDIA/TensorRT-LLM` (13 Total — 13/13 `MERGEABLE`, All 11 Human Replies Posted)

| Group | PR | Branch (`arusli-nv`) | Head SHA | Status (Dec 11, 2:15 PM PT) | Remaining Action |
|---|---|---|---|---|---|
| `main` | [#22535](https://github.com/NVIDIA/TensorRT-LLM/pull/22535) | `fix/bench-client-sse-error` | `0a7aede15e` | Approved, L0 72614 **SUCCESS** (5,962/0), 0 open threads | Reviewer merges |
| `main` | [#22506](https://github.com/NVIDIA/TensorRT-LLM/pull/22506) | `ft/combined-adp-disagg` | `9a7f5e787f` | Approved, morning conflict resolved, CI `#90987` running, 0 open threads | Reviewer merges once `#90987` passes |
| `main` | [#22507](https://github.com/NVIDIA/TensorRT-LLM/pull/22507) | `ft/combined-runtime` | `7227d4c34e` | Approved, L0 75560 **SUCCESS** (87 stages, 0 failed), 0 open threads | Reviewer merges |
| `main` | [#23830](https://github.com/NVIDIA/TensorRT-LLM/pull/23830) | `fix/mla-order-barrier-race` | `89efc3bfe9` | Draft (standalone PrimTS FP8 MLA decode deadlock fix + vendor patch refresh). Actions green; L0 `#75740` passed **159,978** tests (all MLA/GB200 green; 1 unrelated A100 disagg flake `test_llm_disagg_gen_cancelled`) | Undraft, rerun `/bot run`, route to PrimTS/attention owners |
| MVP A | [#22600](https://github.com/NVIDIA/TensorRT-LLM/pull/22600) | `wide-ep-ft/A-flag-ft-all-to-all` | `102cac8c16` | Approved, L0 73921 **0 failed** (10,445/0), both `brnguyen2` nits answered | Attach `ci: full pre-merge approved` |
| MVP B | [#22674](https://github.com/NVIDIA/TensorRT-LLM/pull/22674) | `wide-ep-ft/B-eplb-spare-slots` | `85c2300fe9` | Approved, L0 75506 **0 failed** (166,991/0), both `chienchunhung` fixes pushed & replied | Attach `ci: full pre-merge approved` |
| MVP C | [#22675](https://github.com/NVIDIA/TensorRT-LLM/pull/22675) | `wide-ep-ft/C-membership` | `505d0c386a` | Approved, L0 73958 **0 failed** (754/0), **0 open threads** | Attach `ci: full pre-merge approved` |
| MVP D | [#22676](https://github.com/NVIDIA/TensorRT-LLM/pull/22676) | `wide-ep-ft/D-mnnvl-membership-memory` | `7d8cf8b1c7` | Approved, L0 73957 **0 failed** (129/0), **0 open threads** | Attach `ci: full pre-merge approved` |
| MVP E | [#22729](https://github.com/NVIDIA/TensorRT-LLM/pull/22729) | `wide-ep-ft/E-node-supervisor` | `72deb6fa2d` | Draft, approved, L0 75503 **0 failed** (167,975/0), **0 open threads** | Undraft + attach label |
| MVP F | [#22730](https://github.com/NVIDIA/TensorRT-LLM/pull/22730) | `wide-ep-ft/F-failover-rejoin` | `86799584bc` | Draft, L0 75504 **0 failed** (168,504/0), all 4 `chienchunhung` fixes pushed & replied | Reviewer approves + attach label |
| MVP G | [#22731](https://github.com/NVIDIA/TensorRT-LLM/pull/22731) | `wide-ep-ft/G-serving-multinode-docs` | `6bf6075380` | Draft, approved, L0 75564 **0 failed** (168,772/0), all 3 `chienchunhung` fixes pushed & replied | Attach label |
| MVP H | [#23193](https://github.com/NVIDIA/TensorRT-LLM/pull/23193) | `wide-ep-ft/H-follow-ups` | `e015d5f28e` | Draft, L0 75510 **0 failed** (168,870/0) + 4-node R1 E2E `9891533` PASS, 0 open threads | Attach label; click DCO "Re-run" (>250-commit cap); decide if `token_ban.py`+`runner.py` stay in H or split to `main` |
| Follow-up | [#23828](https://github.com/NVIDIA/TensorRT-LLM/pull/23828) | `wide-ep-ft/follow-ups-all` | `f6bcd6dfcd` | Draft (stacked on H), L0 75735 **SUCCESS / 0 failed**, `api-compatible` PASS | Cherry-pick individual commits after H lands (supersedes closed `#23521`, `#23668`, `#23753`); click DCO "Re-run" |

### Fork (`arusli-nv/TensorRT-LLM`) & Off-Cluster Anchors
- **Fork branches (15 total, spotless):** `main` (synced to upstream `586034bace`), the 13 active PR branches above, and `wide-ep-ft/handoff-archive` (orphan branch holding all text/CSV/SVG/patch/script/skill/agent-setup artifacts).
- **Read-only historical tags:** `archive/phase1`, `archive/v5-final`, `archive/evidence-2026-11-18`, `archive/phase2-pre-pr`, `archive/notes`.
- **Invention Disclosure:** Anaqua ISF `26-SC-4545` / Disclosure `82022068` — *"Graph-Preserving Failover and Restoration for Expert-Parallel Inference"*.
- **Binary artifacts NOT in GitHub** (bundled in `~/wideep_ft_transfer_2026-12-11.tar.gz`, ~44 MB): `DESIGN_DOC.docx`, `HANDOFF_WIDEEP_FT.docx`, `deck_prod.pptx`/`.pdf`, `deck.pptx`, `summary_slide.pptx`, `next_steps_slide.pptx`, `future_work_appendix.pptx`, `comparison_vllm_sglang_4row.pptx`, `wideep-ft-ref-dec5.pptx`.

---

## 3. Complete Agentic Setup & Evolution Playbook (Day 1 Nov 3 → Dec 11)

This section distills **five weeks of operating frontier coding agents at scale** (from early Claude Code sessions burning 54B tokens to our lean multi-model Cursor Lead + autonomous tmux workers + cross-model blind judge + user proxy stack).

### A. Era 1 (Nov 3–24, Claude Code + `slurm-broker` MCP) — What Blew Up
- **Measured disaster (Nov 12–24):** **~54 billion input tokens** spent across ~500k context per main-session call, ~2.7k lead + standing-tutor messages, **441 timer/tick polls**, ~1,200 Opus subagents at 5–10M tokens each, ~10 tracks in flight simultaneously, and **2,286 Slurm jobs** (**47% cancelled**, avg 1.9 nodes — utilizing only ~5% of the short QOS's 2×64-node capacity!).
- **Root causes:**
  1. **Standing second chat ("tutor")** duplicated full context and generated meta-chatter instead of shipping work.
  2. **Timer/tick loops & `sleep`-polling** re-fed 500k context every few minutes even when nothing changed.
  3. **Unscoped subagents** ("read `DESIGN.md`") blew 5–10M tokens per subagent and returned unverified summaries that drifted from raw files.
  4. **Too many concurrent tracks (~10)** caused constant context switching, stale assumptions, and mid-flight spec redesigns.
  5. **Tiny unbundled Slurm jobs + short/normal twins** wasted queue time and triggered idle-GPU alerts; cancelling twins manually failed half the time.

### B. Era 2 (Nov 24–Dec 11, Cursor Lead + Multi-Model Autonomous Architecture) — What Worked
We replaced Era 1 with a **4-role, multi-model architecture** that cut token burn dramatically while driving 13 PRs, 200+ GB200 node-hours, a blog-grade design doc, and a 40-slide talk to completion:

| Role | Best Model Choice | Cadence & Scope | Why This Model / Pattern Won |
|---|---|---|---|
| **Interactive Lead** | `claude-opus-5-5-high` (or latest frontier Opus / Gemini) | One main chat with user; ≤2–3 tracks in flight (2 GPU slots + 1 code track) | Keeps turns fast so user can steer anytime; owns prioritization, final synthesis, and unblocking workers. Never restarts chat manually — relies on automatic context compaction backed by lean `STATUS.md`. |
| **Autonomous Overnight Workers** (`run_pr_worker_v2.sh`, `run_doc_worker.sh`) | `claude-opus-5-5-high` | Headless `cursor-agent -p --resume "$CHAT"` in `tmux`, **rotating to a fresh chat every 10 turns** (`ROTATE_EVERY=10`), 60–75 min timeout/turn | Deep multi-file C++/Python/benchmark execution without waking the user. Rotating every 10 turns prevents context rot & token bloat while `CHECKLIST.md` + `PR_WORKER_LOG.md` preserve state cleanly. |
| **Cross-Model Blind Judge** (`judge.sh`) | `gpt-5.6-sol-xhigh` (always a **different model family** from the writer!) | Runs on every diff vs last accepted snapshot (`talk.accepted.py`, `DESIGN_DOC.md`) | **Huge win:** a different model family catches subtle overclaims, degradation, lost content, and self-rationalization that the writer family blindly approves! Rate every hunk `BETTER` / `SAME` / `WORSE`; promote ONLY on `VERDICT: PASS`. |
| **User Proxy Supervisor** (`run_proxy.sh`) | `gemini-4-neon-high` (fast, huge context, different family) | Runs every 10 min in `tmux`; reads `USER_VALUES.md` + last 60 user prompts + `scoreboard.sh` | Simulates the user's exact quality bar overnight: posts ≤3 concrete `PROXY:` pushes to `LEAD_TO_WORKER.md` and `proxy-to-lead.md` (catching idle GPUs, lax standards, regressions, or process-spinning). |
| **Parallel Subagents** (readouts, audits, greps, mechanical edits) | `claude-sonnet-5-5-high` for mechanical/log/grep/apply; `opus`/`gpt` for adversarial break-it review | Short, scoped, blocking inside the turn; exact `file:line` pointers + read cap + required raw proof | **Critical discovery:** background subagents **die when a turn ends**! Run analyses as blocking parallel subagents inside the turn; only independent OS/Slurm jobs survive across turns. |

### C. Exact Autonomous Invocation & Guardrail Recipe
1. **Headless Cursor worker command (copy-paste template):**
   ```bash
   timeout 75m ~/.local/bin/cursor-agent -p \
     --resume "$CHAT" \
     --model claude-opus-5-5-high \
     --auto-review --sandbox disabled --trust \
     --workspace "$REPO" "$prompt"
   ```
2. **Mandatory loop safety rails (learned the hard way on Dec 4!):**
   - **Hard wall-clock deadline (`DEADLINE_FILE`) + sentinel (`STOP_PR`)** — never rely solely on idle detection (our Dec 4 `run_worker3.sh` reset its idle timer on its own output and ran past 09:00!).
   - **Hash-based progress check:** `sha256sum` `PR_WORKER_LOG.md` + `CHECKLIST.md` before/after each turn; abort after 3 unchanged turns.
   - **Never gate a worker deliverable on a sleeping lead:** on Dec 4 the lead went silent for 427 min (02:15–10:12) and blocked `SOURCES.md` append + deck render. Give the autonomous worker write access to every file on its critical path!
   - **Every gate needs an exit path (rebuttal protocol):** our first blind judge deadlocked (0 accepted) because it was all-or-nothing and ignored worker rebuttals. Fix: judge reads `pptx-changes.md` / `doc-proposals.md` + `SOURCES.md` and accepts any hunk defended with verifiable evidence.
   - **Snapshot before autonomous polish passes:** keep `archive/<milestone>` git tag + `.guard/*.accepted` copies so any regression is trivially diffed and reverted.
3. **`.cursor/permissions.json` (Auto-review without approval-card stalls):**
   - An autonomous run that hits an approval modal halts for hours (we lost 4 hours overnight once!).
   - **Allowlist (`terminalAllowlist` + `autoRun.allow_instructions`):** read-only git/gh/Slurm, `sbatch`/`scancel` of your own jobs, repo edits, `git add/commit -s/worktree/fetch/cherry-pick/push --no-verify fork`, `--force-with-lease` on feature branches in disposable worktrees, `/bot run`, PR description edits, verified replies/resolutions on `_Automated review finding, not manually verified._` threads, draft PRs targeting feature branch, web fetch/search.
   - **Blocklist (`autoRun.block_instructions`):** `rm`/`find -delete`/truncate of non-scratch data, plain `--force` or push to `origin`/`main`, non-draft PRs to `main`, replying to genuine human reviewers, `git reset --hard`/`checkout`/`config` in main checkout, edits to `.cursor/*.json` or `.claude/settings*.json`, `scancel` of other users or `-u` without job IDs.
   - **Lustre sandbox rule:** Cursor's default sandbox scans the entire 26k-file checkout (2–4 min per command!) and blocks Slurm. Always run unsandboxed (`--sandbox disabled` / `required_permissions: ["all"]`) and let Auto-review (`permissions.json`) enforce safety.
4. **Build a `USER_VALUES.md` early:**
   - Distill your actual preferences, quality bar, canonical terminology, banned phrasing, hard scope boundaries, and top pet peeves from your own messages into a ~100-line `USER_VALUES.md`. Both autonomous workers and the proxy read it. This prevented countless style drifts and scope regressions.

### D. The #1 Meta-Lesson: Mechanical Checks Beat Prose Rules Every Single Time
Every rule we wrote *only* as prose in `CLAUDE.local.md` or `retro.md` was violated again within 1–3 turns. Every rule we turned into a **10-line shell/Python check in `scoreboard.sh` or a wrapper script** dropped violations to **0**:
- **Timestamps ahead of clock (happened 4 times!):** agents guessed timestamps while writing heredocs in the same batch as `date`. Mechanical fix: write literal `NOW` and `sed`-replace from `date`, plus `scoreboard.sh` flags any stamp > current time.
- **Banned wording / arbitrary thresholds ("within 2%", "117x", em dashes):** prose rules got ignored; `values_check.sh` grep in `scoreboard.sh` drove hits to 0.
- **Stale chart / missing readout CSVs:** `scoreboard.sh` checked file mtimes (`CSV -nt SVG`) and counted completed failover jobs lacking `readout-<job>.csv`.
- **Missing cherry-pick / wrong commit submitted:** `tools/submit_opt2.sh` refused to submit without `AFTER_SHA` and ran `tools/mla_fix_check.sh` *before* `sbatch` (not inside the job after a queue wait!).
- **PR status hallucinations:** never trust cached summaries ("all 11 PRs can merge", "push voids approvals" — both false!). `tools/pr_status.sh` queried live `mergeStateStatus`, required checks, labels, and open threads with authors before every report.
- **Dropped `/bot run` comments:** posting `/bot run` seconds after a push fails Blossom-CI auth on `mergeable == UNKNOWN`, and posting in parallel triggers `Job re-run not allowed`. Fix: `tools/bot_run.sh` polls until `mergeable != UNKNOWN` and loops **sequentially**.

### E. Anti-Hallucination & Verification Rules That Saved Weeks
1. **Treat every subagent finding, audit row, and "corrected sentence" as an unverified lead — NEVER a fact:** 3 of ~20 claims-audit rows were wrong; a false breaker P2 wasted 2 unit jobs + 2 commits. **Always read the cited `file:line` and raw data yourself before editing code or prose.**
2. **Require exact provenance in every subagent brief:** every number reported by an agent must include the exact command or `file:line` that produced it; never copy an unsourced digest into a state file.
3. **Never inspect rendered figures in the same tool batch as rendering them** (you'll read the stale previous image!), never trust thumbnails or script output, and always extract & inspect full-size PNGs straight from the rebuilt `.docx`/`.pptx`.
4. **Single style authority per craft:** `.claude/skills/{figures,writing,slides,speaker-notes}/SKILL.md`. Delete every competing style `.md` — competing style docs guarantee drift.
5. **Generalize every user correction across ALL artifacts:** when the user flags one figure/paragraph/harness bug, grep and sweep **every sibling figure/section/harness** in the same pass, and never silently revert previously approved items.
6. **Start the longest critical-path agent FIRST** at the top of every turn — don't burn 30 minutes on serial small chores before kicking off the 45-minute critical path.
7. **Always run a control lane (`fix minus product line`) on new tests:** caught a vacuous `pidfd` spy (which matched Popen's own exec-error pipe reusing the same fd integer!) before it shipped.
8. **For behavioral fixes, review first, then run GPU units** (running units in parallel with breaker review wasted GPU jobs when review superseded the commit).
9. **Settle open GPU-only unknowns with the smallest 2-thread probe BEFORE writing units or proof specs:** saved hours after `L2-DEAD-RELEASE` spent 2.5 h on units/specs before a 26-min GPU proof revealed `cuMemRelease` took the global CUDA driver lock on the very first failure.
10. **Check `git log --grep=<quantity>` before freezing any memory/timing pass rule:** avoided re-discovering a known +5.5 GiB one-time PyTorch growth already documented in commit history.
11. **Check `/proc/<pid>/wchan` before installing profilers** (`py-spy` isn't in the image and needs `ptrace`).

---

## 4. Master Catalog of Technical, Cluster, Benchmark & CI Traps

### A. Cluster, Slurm, & Container Traps
1. **Never edit files a running Slurm job reads (Nov 9):** refreshing a worktree or editing Python mid-run voided 2 jobs. Jobs must copy/archive their exact commit SHA into node-local `/tmp/<tree>-<jobid>` at startup.
2. **Never trust a checkout's compiled `.so` to match `HEAD`:** verify a new symbol/type name inside the actual `.so` before claiming an "exact commit" GPU run.
3. **Smoke every new harness, command, or partition first:**
   - Run `py_compile`, `bash -n`, symbol checks against HEAD, and a 1-request / 1-file smoke before multi-node packs (wrong `trtllm-bench` flag once wasted 12 runs).
   - A new partition (e.g. GPU-less `cpu` partition) needs a container import smoke first (`tensorrt_llm` requires `libcuda.so.1` and fails on GPU-less nodes!).
   - After `sbatch`, read the job's first `.out` lines once `RUNNING` before recording it healthy (catches 20-second preflight rejections immediately).
4. **Slurm `sbatch --export` splits on commas!** Passing `LOADS=4,128` inside `--export` silently broke the list (`128` vanished!). Pass list-valued variables via the outer shell environment (`export LOADS="4,128"; sbatch --export=ALL ...`) and echo them in the job header.
5. **Teardown `pkill -f` self-kill bug:** `bash -c 'pkill -f "serve.py..."; rm /dev/shm/...'` matches its *own* command line and kills itself before cleaning `/dev/shm`! That leaked EPLB host weights onto 269 nodes! **Always bracket the first char: `pkill -f "[s]erve.py"`** and assert cleanup step exited `COMPLETED`, not `Killed`.
6. **Multi-cell job cleanup SIGKILL cascade:** in multi-cell packed jobs (`9505857`), when the first cell finished cleanup, sibling cells' server `srun`s got SIGKILLed. Synchronize cells with a barrier before calling `stop_server`.
7. **Stale `/dev/shm` EPLB segments:** always use unique `TRTLLM_EPLB_SHM_NAME="trtllm_ft_${SLURM_JOB_ID}"` and wipe `/dev/shm/trtllm_ft_*` before and after runs.
8. **MPI env leakage into independent 1-rank worlds:** explicitly `unset OMPI_COMM_WORLD_RANK OMPI_COMM_WORLD_SIZE OMPI_COMM_WORLD_LOCAL_SIZE` (and `PMIX_*`/`PMI_*` in bare python probes) before launching `_llmapi_node_supervisor`.
9. **Wheelhouse pin mismatch (`quack-kernels`):** `quack-kernels==0.5.0` broke `cutlass-dsl 4.8.0` (`cute.core.ThrMma`); container's `0.6.2` worked.
10. **Single-client benchmark CPU saturation:** at `c=2048`, 1 Python client process saturates CPU and bottlenecks throughput; shard across 4 parallel client processes.
11. **Lustre metadata & worktree discipline:** avoid creating 10 full 26k-file worktrees on Lustre (`git worktree add` takes 3.2 min; sequential `rm -rf` across 10 worktrees took 56 min!). Reuse one Python worktree with `git checkout`, or use git plumbing / `/tmp` sparse checkouts for quick rebases. Always set `core.checkStat minimal` and wrap Lustre scans in `timeout`.

### B. Experimental Design & Benchmarking Rigor Traps
1. **Confounded arm × node or arm × failure-position designs:** `b,a,a,b` put arm `a` on nodes that never saw `b`; `b,a,b,a` gave one arm the slow 3rd failure position. **Rule:** map out the explicit `(node × arm)` and `(failure_position × arm)` matrix before freezing any paired spec; set pass bars *per position*, not pooled across unequal positions.
2. **Process-history leakage across arms:** running arms A and B inside the same server processes leaked prior copy/allocator history across arms. When state can persist in a process, give each arm fresh processes (one arm per job or per node).
3. **Observer effect from `stream.synchronize()` in probes (`9801171`):** splitting phases with `stream.synchronize()` may remove the race/stall you're trying to measure! Use CUDA events or sync-free timestamps; if a hook perturbs execution, alternate hooked vs unhooked failures in the same job.
4. **Never derive sub-second phase durations from polled state (`rejoin_pause_s`):** polling missed sub-second transitions and silently logged `None` in half the cycles. **Rule:** phase boundaries come strictly from the authority's own monotonic transaction timestamps (`began_unix_ms`, `ready_unix_ms`, `ended_unix_ms`), and readouts exit 1 on unexpected `None` or unmatched faults.
5. **Group readouts by fault kind AND match events by identity (signalled ranks), never time-only:** time-only matching let a few ms of clock skew grab the next fault's transaction; ungrouped medians mixed crash/node/hang latencies.
6. **Detect & replace faulty/stalled runs mechanically:** `tools/stall_check.py` flags any run whose post-burst step-time profile diverges >1.5% from siblings on the same nodes (`9591468` was +15% stalled). Replace corrupted runs cleanly — never silently drop outliers to bias a cost down, and check stated bounds with disclosed outliers both in and out.
7. **Always readouts from `readout_failover.py`, never driver summaries:** driver summaries measured kill-to-commit 0.2–0.6 s higher than authority transaction logs.
8. **Standard `benchmark_serving` hides SSE errors:** upstream OpenAI client ignores SSE `{"error": ...}` and reports aborted streams as short successes. Use `#22535` or `examples/wide_ep/fault_tolerance/stream_client.py`.
9. **Supervisor 600 s restart budget in multi-kill sweeps:** supervisor gives up if 3 replacements exit within 600 s of starting. Rotate victim nodes so each replacement serves ≥600 s before being killed again.
10. **Fold ride-along log-only probes into scheduled jobs:** before launching a new 4-node probe, check `CHECKLIST.md` for non-perturbing log-only questions that can ride on the same cell.
11. **Remember log-line consumers when refactoring:** moving/reordering log lines breaks readout parsers — grep `tools/` for any log string you move!

### C. Wide-EP FT Engineering Gotchas
1. **PrimTS FP8 MLA Decode Deadlock (real `main` bug, NOT FT!):** Under heavy GB200 serving load, softmax warp groups 0/1 deadlock on named barriers 5/6 due to missing TAIL sync at work-tile boundaries (`prims_ts/kernels/mla_decode/throughput_2cta/`). Fixed in standalone PR `#23830` (`89efc3bfe9`). **Apply `#23830` first if hitting FP8 MLA decode hangs on `main`!**
2. **Vendor-sources lock (`3rdparty/vendor_sources.lock.yaml`):** Never edit vendored trees without refreshing the lock/patch via `python3 scripts/vendor/manage.py patch <vendor> refresh` (else pre-commit `vendor-sources-check` fails).
3. **EPLB lock-free snapshot & shutdown deadlock (`#22674`):** `end_iter()` can return before the EPLB worker swaps `oldRankExpertIds` (`getOldRankExpertIds()` takes no lock), and `MoeLoadBalancer::shutdown()` hung in `waitCpuStage` after an interrupted forward. Fixed: `current_placement()` calls `check_slots_writable()`; `FaultTolerantMoeLoadBalancer.shutdown()` calls `abandon_iterations()` once `iter_id > 0`.
4. **Recompute subtleties (`#22730`, `#22731`):**
   - `reset_for_recompute` grows `py_orig_prompt_len` → broke `min_tokens` (re-banned EOS). Fixed by counting from C++ `orig_prompt_len` (`token_ban.py`). *(Check `penalties.py:321-323,409` if presence/frequency penalties across recompute matter later.)*
   - Stateful logits processors (thinking-budget `_end_progress`) advance on discarded steps → fixed via `RequestStatefulLogitsProcessor.reset_request` opt-in before context steps.
   - `base_worker.py` `submit()`/`resubmit()` window between engine enqueue and storing backend ID → fixed via `_enqueue_in_progress()` span waited on by `outstanding_requests()` (LoRA prep outside span).
   - Streamed multi-prompt batch error emitted premature `[DONE]` → fixed so `generator_wrapper` sends the single terminal `[DONE]`.
5. **CUDA vs NVML index mismatch & checkpoint fingerprint (`#22731`):**
   - Supervisor lists CUDA GPU UUIDs once in a context-free child process over a dedicated pipe, queries NVML by UUID, and refuses `CUDA_VISIBLE_DEVICES`/`CUDA_DEVICE_ORDER` in `env_overrides`.
   - Checkpoint fingerprint hashes all non-hidden top-level JSONs + name, size, first MiB, and last MiB of every HF weight shard (target + draft; non-HF loaders refused).
6. **MiniMax-M3.1 + DSpark config pins:** Built-in model (not `modeling_v2: require` / MegaMoE), `moe_config.backend: CUTEDSL`, `sparse_attention_config: {algorithm: minimax_m3, implementation: msa}`, `enable_block_reuse: false`, `max_seq_len > 4096` (so draft KV shares target KV manager).
7. **Low-load MiniMax-M3.1 healthy gap (−3.8% at 4 req/GPU):** Solely because the small-decode BF16-combine fast path lacks `active_rank_mask` support and is turned off under FT (R1 at 128 req/GPU is 0.0%).
8. **Protocol pins:** `TRTLLM_NVLINK_ONE_SIDED_A2A_SYNC_PROTOCOL=fence`, `TRTLLM_NVLINK_ONE_SIDED_A2A_FORCE_CFT=0` (CFT is out of scope).
9. **Dead ends NOT to retry (all GPU-proven closed):**
   - `L2-PAGEABLE-WARM` (`9796819`): pre-warming pageable host weights failed Gate 4 offline; keep H's page-locking path.
   - `L2-DEAD-RELEASE` (`9814268`): backgrounding `cuMemRelease` still contends on global CUDA driver lock.
   - `POST-RESUME-SLOW` (`9831784`): not Python GC (0 GC pauses ≥20 ms); split across ranks in `HOST:forward`.
   - `RESTORE-SECOND-SLOW` (`9885716`): per-chunk sync in `_stage_slots` not reproduced (0.98× vs 1.00×; rack noise).
   - `AREA4-1` (`9716475`): flushing response thread before `os._exit` is a no-op (`_broadcast_event_loop_error` at `base_worker.py:1597-1693` never enqueues onto `ipc_batched`).
   - `POP-NUMA`: Linux automatic NUMA balancing is already off on GB200 nodes.
   - `KV-SHRINK` chunking (`9804152`, `9814349`): `impl.resize` is linear in bytes (`OWN-WORK`); needs C++ profiling inside `VirtMem::shrink`/`submitMigrationBatch`.
   - MNNVL unmap floor (~482 ms on 1 survivor, `9804152`): intrinsic to current CUDA driver MNNVL unmap sync.

### D. Git, GitHub, & Blossom CI Gotchas
1. **Query exact Blossom CI failure names directly** (GitHub only shows counts!):
   ```bash
   curl -sS -L -m 30 "http://tensorrt-llm.tensorrt-llm-ci-report.sc2-paas.nvidia.com/api/job/LLM/main/L0_MergeRequest_PR/<PIPELINE_ID>?partial_view=1"
   # Parse d["data"]["tests_by_stage"] for status in ("FAIL", "FAILED", "ERROR")
   ```
2. **Probot DCO 250-commit cap:** PRs with >250 commits (H `#23193`, `#23828`) fail Probot DCO automatically. Check `git rev-list --count <base>..<head>` before pushing; verify local sign-offs and click **DCO "Re-run"** on GitHub (or wait for A–G to merge).
3. **`api-compatible` label required** on any PR touching `llm_args.py` / API stability surfaces (stacked PRs inherit A–H's diff against `feat/wide-ep-ft-mvp`!).
4. **`gh pr edit --add-label` broken on older `gh` CLI** (`Projects (classic) is being deprecated`): use REST API instead: `gh api repos/NVIDIA/TensorRT-LLM/issues/<PR>/labels -f 'labels[]=api-compatible'`.
5. **Pre-commit & DCO hygiene:** Always `git commit -s` (never type `Signed-off-by` manually or add co-authors). On hook reformat, re-stage and re-run `git commit -s` (never `--amend` a failed commit). One-line docstring summaries avoid `D205` pre-commit churn; run `pre-commit run ruff --files <paths>` first. Copy `~/.cache/pre-commit` to `$TMPDIR/pre-commit-home` if read-only.
6. **Golden manifest & serving schemas:** Any `BaseLlmArgs`/`TorchLlmArgs` change needs `python3 scripts/generate_llm_args_golden_manifest.py`; serving YAML schema changes need `python3 scripts/generate_trtllm_serve_schemas.py` + `pytest -m cpu_only tests/unittest/llmapi/test_trtllm_serve_config_schemas.py`.
7. **Cross-PR test monkeypatch check:** Before carrying a fix across stacked PRs (e.g. E → H), grep target tests for monkeypatches of the changed calls (saved us 2 unit jobs on `open_store`).
8. **Blossom `UNSTABLE` on `feat/wide-ep-ft-mvp` PRs ≠ failures:** check failed count (`0 failed`); `UNSTABLE` only means `ci: full pre-merge approved` isn't attached yet so multi-GPU stages were skipped.
9. **Approvals survive pushes** in this repo (don't falsely assume a push voids approvals); always read live `mergeStateStatus` via `gh pr view`.

---

## 5. Key Architecture Invariants & Code Map (At H `e015d5f28e`)

| Subsystem | Key Files | Core Invariant |
|---|---|---|
| Config & allowlist | `tensorrt_llm/_wide_ep_fault_tolerance.py` | `SUPPORTED_ARCHITECTURES`, FT-off = `main`, refuses non-HF loaders & `CUDA_VISIBLE_DEVICES` in `env_overrides` |
| Membership & Authority | `tensorrt_llm/_torch/distributed/membership/{authority.py,startup.py,host_exchange.py,FAULT_TOLERANCE_DEVELOPER_GUIDE.md}` | 1-rank MPI worlds; 2-barrier `PROPOSE→INSTALL→COMMITTED` monotonic generations; wait-for-graph hang detection (60 s); 8-byte epoch packets (`0` tears / 166B packets) |
| All-to-all & Abort | `tensorrt_llm/_torch/moe/fused_moe/communication/{execution_state.py,nvlink_one_sided.py}`, `cpp/tensorrt_llm/kernels/moe/communication/moeAlltoAllKernels.h` | Fixed-VA `active_rank_mask` (4×64-bit), delayed pinned-host `abort` poll (`kAbortPollCycles`), single end-of-step `check_incomplete_rounds()` (+3.5 µs GPU), VMM remap on membership change for late-write fencing |
| VMM Spare Slots & EPLB | `cpp/tensorrt_llm/runtime/moeLoadBalancer/unbackedSlotMemory.{h,cpp}`, `tensorrt_llm/_torch/moe/fused_moe/eplb_expert_restore.py` | Unbacked VA spare slots (~42 MiB scratch while healthy); shrink KV → map freed physical pages → restore from host RAM → rewrite slot table in place |
| Recovery & Recompute | `tensorrt_llm/_torch/pyexecutor/rank_failure_{recovery,model_load,memory}.py` | Full preemption-path recompute (2–6 s); `orig_prompt_len` for `min_tokens`; `RequestStatefulLogitsProcessor` opt-in reset; `_enqueue_in_progress()` span in `base_worker.py` |
| Supervisor & Health | `tensorrt_llm/llmapi/_llmapi_node_supervisor.py`, `tensorrt_llm/serve/fault_tolerance_health.py` | Per-node supervisor restarts failed ranks on same GPU (NVML queried by CUDA UUID); `/fault_tolerance_status` JSON endpoint |
| Follow-up Perf (`#23828`) | `unbackedSlotMemory.cpp`, `rank_failure_recovery.py`, `deepseek_v3_weight_mapper.py`, `examples/wide_ep/fault_tolerance/` | VMM `setBacked` segment batching (−350 ms), fast rejoin gather (`212→2 ms`), replacement load-plan read-ahead (`251→118 s` load), parameterized Slurm failover harness |

---

## 6. Final Post-Cluster Checklist (Zero GPU Needed)

1. **Download your personal files off cluster before access closes:**
   - `~/TRANSFER_CONTEXT.md` (this file — your single cold-start + lessons master file)
   - `~/HANDOFF_WIDEEP_FT.docx` (upload to Google Docs and share with Chien-Chun & team)
   - *(Optional if you don't already have local copies of your `.pptx` decks / `DESIGN_DOC.docx`)*: `~/wideep_ft_transfer_2026-12-11.tar.gz` (44 MB — contains all binary `.pptx`/`.docx`/`.pdf` decks + entire archive).
2. **Merge the 3 approved `main` PRs:** `#22535` (green), `#22507` (green), and `#22506` (once CI `#90987` finishes).
3. **Attach `ci: full pre-merge approved`** on `A–H` (`#22600`–`#23193`) and click **DCO "Re-run"** on `#23193` & `#23828` (all 11 human review replies are already posted!).
4. **Undraft `#23830`** (PrimTS FP8 MLA decode fix; L0 `#75740` had 159,978 pass + 1 unrelated A100 disagg flake), post `/bot run`, and route to PrimTS/attention owners.
