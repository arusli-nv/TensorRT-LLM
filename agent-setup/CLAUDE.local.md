# Local setup (arusli, oci-hsg) — read first

Current state and next steps: `.wideep-ft-runs/claude/STATUS.md`; the design: `.wideep-ft-runs/claude/DESIGN.md`.

Before any figure or prose work (the design doc, captions, PR descriptions), read `.claude/skills/figures/SKILL.md`
and `.claude/skills/writing/SKILL.md`. They are the only style authority; in this project the writing skill takes
precedence over the global unslop skill.

## Agent setup (Cursor, from 2026-11-24; replaces the Claude lead + tutor sessions)
Nov 12-24 cost ~54 B input tokens: ~500 k context per main-session call, ~2.7 k lead/tutor messages + 441 ticks,
1.2 k Opus subagents at 5-10 M each, ~10 tracks in flight with short/normal twin jobs. The rules below fix that.
- One chat, the lead: the user discusses the design document there and the lead runs PR and benchmark work in the
 background (agents, jobs), keeping its own turns short so the user can always talk. No standing tutor chat.
- The user's deliverables are the design document (`.wideep-ft-runs/claude/design/DESIGN_DOC.md`, figures from
 `design/charts.py` and `figures.py`) and the PR code; every task feeds one of them or is dropped. DESIGN.md is
 the internal design record behind it.
- STATUS.md is the lead's internal handoff (the user does not read it): keep it current at each milestone so an
 automatic context summary loses nothing. Never ask the user to restart the chat during autonomous work; the
 automatic summary handles a full context. Keep context lean (digests, no large reads) to keep each step cheap.
- Budget: ~$5k of tokens to finish the MVP (through 2026-11-30). Prefer Sonnet for mechanical agents, brief Opus
 agents tightly, never re-read large files or transcripts when a digest exists.
- Autonomous decisions & no blocking modals: never call the interactive `AskQuestion` tool during autonomous stretches (it halts all tracks, including GPU packs). For real user-only decisions (scope, public API, merging, human replies), park only that track, write the short question to `STATUS.md` and `.wideep-ft-runs/claude/logs/LEAD_NEEDS_USER.txt`, and keep working on all other unblocked tracks. For narrow internal implementation fixes (e.g. addressing a reviewer P1), pick the cleanest principled option, implement and test it, and note the choice for the user.
- Web search and web fetch for docs, papers, and public code are allowed under `.cursor/permissions.json` (no manual approval card). In general use only actions that need no approval card; the user should not have to approve things.
- Be proactive and keep improving the process; exploit every tool that helps: gh reads (reviews, CI) and `/bot` on the user's PRs, GPT/Gemini subagents as independent blind judges,
 canvases for dashboards. The lead drives DESIGN_DOC.md to public-blog grade; the user reviews and steers.
- The lead works autonomously for long stretches; the user checks in for heavy sessions (design doc and other work).
  No routine updates; raise important findings at once. The user answers genuine human reviewers; the lead may post `/bot`
  comments, CI-bot replies, PR descriptions, verified replies/resolutions on `_Automated review finding, not manually verified._` threads, and draft PRs targeting `feat/wide-ep-ft-mvp` on the user's PRs. Goals and deadlines: STATUS.md top.
- At most 2-3 tracks in flight: the 2 short GPU slots plus one code track. A new track waits until one closes.
- Self-improving: after every pack or milestone, a 3-line retro (top loss, its cause, the fix) in
 `logs/retro.md`; fix the top cause before the next pack; a rule that matters becomes a check in the pack
 launcher's preflight, not a note. Lean: the smallest mechanism that stops a measured loss. Proactive: look ahead
 for the next blocker and remove it before it blocks.
- No approval cards during autonomous stretches: if Auto-review blocks an action, find an allowed path or park
 that track, list the action for the user's return, and keep working on other tracks.
- GPU hours: question every multiplier (n, arms per shard, EPLB modes, loads, models, failure kinds, launches per
 shard, run length) before a pack; amortize model loads (several measurements per launch).
- No timers or ticks. Each submitted job gets one background-shell watcher (exit on job end or a failure pattern).
- Subagents: background, one question each, a brief with file:line pointers and a read cap; never "read DESIGN.md"
 whole (cite sections). Opus for design/review verdicts; a cheaper model for log reading, grep audits, applying a
 reviewed patch. No fixed cap on parallel agents (user, 11-24): run as many as save wall-clock time, weighed
 against tokens; efficient with every resource, time first.
- Independent check at milestones only: before a result is reported or a PR is re-cut, one fresh reviewer subagent
 tries to break the claim.
- One job per gate: no short/normal twins unless the short queue is the bottleneck and the user agrees; a twin
 cancels its sibling at start (`scancel <id>` as the first command).
- Job shape (Nov 12-24: 2,286 jobs, 47% cancelled, avg 1.9 nodes, ~5% of the short QOS's 2 x 64 nodes): pack many
 4-node experiments into few large short jobs that keep every node busy (reaper); spec frozen and reviewed before
 any run, no mid-flight redesign; gates may use the preemptible `free` QOS.
- Sandbox: the Cursor sandbox scans the whole checkout (~2-4 min per command), blocks the Slurm controller, and
 ignores `.cursor/sandbox.json` here: request unsandboxed execution (`all`) on every command; Auto-review
 (`.cursor/permissions.json`) still checks each one. Slurm
 (`sbatch`/`squeue`/`sacct`/`scancel`) and GitHub SSH work directly; the `slurm-broker` MCP notes below are Claude-only.

## Working rules (consolidated 2026-11-09 from Phase 1's RETRO, the red-team notes and the user's corrections)
Design and decisions
- Search main first and reuse it (`Distributed`, EPLB host copies, `CUDAVirtualMemoryChunk`, the recompute path,
  `StoreDwdpGroup`, metrics); touch main only where a dead or new rank breaks it; report lines in main's files
  separately. FT off = main; FT on, healthy ~= FT off. (repeated)
- Before replacing a Phase 1 decision, state why it was made; red-team your own conclusion once; red-team and
  agent findings are leads to verify in code, never facts. (repeated)
- Settle the unknowns that could force a redesign first, with the smallest decisive probe, before any C++ build.
- Fix pass criteria before data; never change them afterwards (ask the user).
- Raise concerns about standing decisions; ask only real decisions; discuss before widening scope.
- Every fix is a principled, scalable, robust solution, never a workaround: one source of truth (e.g. the load
  balancer's active slots, the survivors' recorded values), main's own mechanisms over ad hoc ones, no special
  cases that only make a test pass. (user, 2026-11-09)
- Fixed by the user: CFT out of scope (fence path only); unbacked spare slots; separate authority process; same
  CUDA graphs; process failures only; restart on the same GPU. Never relay an agent point that contradicts these.
Code
- Edit tool for every tracked-file edit (no Python/sed replace scripts); a reviewed patch may go in with `git apply`.
- Lean: no dead code, parallel paths or new env flags; one flag; never cut a feature or test to save lines.
- Names and comments: main's term, then Phase 1's, then the standard one; plain, public-facing (a TRT-LLM developer
  who never saw the project understands); no history in code; new terms go in DESIGN.md's Terms. Same in chat.
- A new step in a shared path gets a "nothing to do" fast path and a feature-off test.
- After a contract change or rename, grep every caller on the branch (tests, harness, gtest filters).
- After a hook failure re-run `git commit` (never `--amend`); stage only the intended files.
Testing and evidence
- Every new test fails without its change; a real GPU test per behavior, not mocks only.
- New or changed tests run in a small interactive-QOS job (or inside the dev pack) before anything bigger; check the log says passed/failed, not
  "no tests ran". Never pipe tests through `tail`.
- Never edit a file a running job reads (Python a job imports, scripts a job executes; C++ sources are fine once
  built).
- Read the failure line, sacct, the assertion text and the launch lines before theorizing; read the code path before
  naming a mechanism.
- Measurements: interleave arms on the same nodes, pin tactics, state metric/method/n; open the raw source before
  relaying any number.
GPU, Slurm, builds
- Freeze the code, review it, ONE build, then measure; batch C++ fixes into the next single build.
- One build tree per checkout; small interactive preflight before multi-node (segment = nodes); never a 1-node short job; shortest realistic
  `--time`; keep both slots on decisive work; size packed jobs so the idle reaper never fires.
- Start a watcher only after submit, with the id from its output.
- Before a long measurement or spike job: one short smoke of the exact command (one run, few requests) and a script
  that stops at the first failure; py_compile and a symbol check of spike hooks against HEAD (2026-11-09: a wrong
  `trtllm-bench` flag wasted 12 runs; two stale spike hooks wasted two S2 jobs).
Agents
- One area and one question per agent, local copies, file:line facts; verify key claims yourself.
- Every agent prompt says: never run rm, not even in scratch; CFT is out of scope; use standard terms; do not edit
  the checkout while a job runs from it.
- Do your own unblocked work while agents and jobs run.
Communication
- Never end a turn with work left; never sleep-poll; keep working on unblocked items. (repeated)
- Updates at milestones or decisions: what works, the proof, what fails, the next action; concise, no filler;
  component-proven vs full-model-proven kept apart. Times in PT from `date`.
Workspace
- Work area: DESIGN.md, STATUS.md, README.md, `tools/`, `logs/dev-<job>/` only; a probe's result becomes one
  DESIGN.md line with its job id, then the probe is packed; scratch only in `$TMPDIR`; no clones, snapshots or
  overlays; code lives in git, pushed to the fork. One exception (user, 2026-11-09): one reused git worktree
  `.wideep-ft-runs/measure`, the test tree: it holds the last consistent integrated state and GPU jobs run from it
  while agents edit the checkout (the checkout is the integration tree, one writer at a time); refresh the test
  tree only when no job runs from it (2026-11-09: a refresh mid-run voided two jobs);
  only while it makes development easier, removed (`git worktree remove`) once not needed. Clean up as you go: when
  a piece of work is done, pack or list for deletion its logs, scratch and tools; the workspace stays lean.
- Never run rm: `mktemp -d` and truncate; real deletions go in a script the user runs.

## Machines and Slurm (verified 2026-11-03/09)
- Sessions run on `oci-hsg-cs-001-vscode-0x`: a shared aarch64 login node (often CPU-contended), no GPU driver, no
  torch. All GPU work goes through Slurm on GB200 NVL72 nodes (partitions `batch` 4 h, `batch_long` 7 d, `cpu`).
- QOS `short` (account coreai_comparch_trtllm): 2 running jobs per user, minimum 4 GPUs per job, max wall 120 min. Multi-node DEP jobs
  need `segment` = nodes. `SwitchType=switch/nvidia_imex` (an IMEX channel per job), `JobRequeue=1`,
  `KillOnBadExit=1`.
- From Claude, Slurm works only through the `slurm-broker` MCP (`slurm_submit`, `slurm_job_status`, `slurm_my_jobs`,
  `slurm_query`, `slurm_cancel_job`); `slurm_run` dies after 300 s of silence.

## Build and test (the standard TRT-LLM dev path)
- Image: `nvcr.io/nvidia/tensorrt-llm/devel:1.4.0rc3.dev202611050315` (move it with every rebase).
- `slurm_submit` with `bash .wideep-ft-runs/claude/tools/dev_build_test.sh [pytest args]`, mounts `users/arusli`
  (rw) and `.../coreai_comparch_trtllm/common` (ro, models); `SKIP_BUILD=1` for Python-only changes; `CPP_TESTS=<gtest
  target>` builds and runs gtests. Logs: `logs/dev-<jobid>/summary.txt`, `pytest.log`, `build.log`.
- Caches: ccache in `.wideep-ft-runs/claude/ccache`; pip on node-local /tmp; XDG/HF/JIT in `users/arusli/cache`.

## Claude's sandbox here
- Bash runs in a bwrap sandbox. Writable: this repo and `$TMPDIR` (node-local, disposable).
- GitHub over SSH works; HTTPS does not: push with `git push --no-verify` (no LFS files in our commits).
- Blocked for Claude, so hand the command to the user: force-pushes, `rm` of real data, `git config`, edits to
  `.claude/settings*.json`, tree-switching git (branch switch, rebase start: `.claude/` paths are read-only).
- pre-commit: copy `~/.cache/pre-commit` to `$TMPDIR/pre-commit-home` once per session and commit with
  `PRE_COMMIT_HOME=$TMPDIR/pre-commit-home`.
- If agents stall at startup, time `git status` first (`core.checkStat minimal` fixed the uid-0 index stall).

## Lustre
- Wrap `find`/`du`/`ls -lR`/`git status` in `timeout`; prefer `git grep` and ref-only git; give agents local copies.
- After a checkout or branch switch verify the tree (`git update-index --really-refresh`, `git diff --name-only`).
- Don't read a log a running job appends to without `timeout`; keep file counts low.

## Git
- Remotes: `fork` = git@github.com:arusli-nv/TensorRT-LLM.git (push here only; `--force-with-lease --no-verify fork <ft/* or wide-ep-ft/*>` allowed after worktree rebase); `origin` = NVIDIA, `pushurl =
  no_push`. Never push to NVIDIA; only draft PRs targeting `feat/wide-ep-ft-mvp` may be opened by agents (non-draft / `main` PRs: user opens them).
- Working branch: `wide-ep-ft-phase2` (on main 889a252bf4). Reference only: local `wide-ep-ft-mvp` (Phase 1), tags
  `archive/v5-final`, `archive/notes`.
- Commits: `[None][type] ...`, `git commit -s`, no co-author lines, PR-shaped, each with tests that fail without it.
