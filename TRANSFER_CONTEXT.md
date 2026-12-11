# Personal Work Context & Transfer Guide — Wide-EP Fault Tolerance (Dec 11, 2026)

*Self-contained continuity file for resuming work on a new machine (with or without GB200 Slurm cluster access). Saved in Cursor's personal store, the portable `.tar.gz` bundle, and fork branch `wide-ep-ft/handoff-archive`.*

---

## 1. Where Everything Lives Off-Cluster (Wipe-Proof Index)

Even if `/lustre/.../arusli` and `/home/arusli` are completely wiped, 100% of the work survives in three places:

1. **GitHub (`NVIDIA/TensorRT-LLM` + fork `git@github.com:arusli-nv/TensorRT-LLM.git`):**
   - **3 `main` PRs (all approved & `MERGEABLE`):** `#22535` (`0a7aede15e`), `#22506` (`9a7f5e787f`), `#22507` (`7227d4c34e`).
   - **Standalone `main` Draft PR: [#23830](https://github.com/NVIDIA/TensorRT-LLM/pull/23830) (`fix/mla-order-barrier-race`, `89efc3bfe9`, on `origin/main` `5d2c44a1e8`; GPU-proven PrimTS FP8 MLA decode barrier-deadlock fix with refreshed vendor patch).
   - **8 Core MVP PRs (`feat/wide-ep-ft-mvp`, all 0 failed tests):**
     - A `#22600` (`102cac8c16`), B `#22674` (`85c2300fe9`), C `#22675` (`505d0c386a`), D `#22676` (`7d8cf8b1c7`), E `#22729` (`72deb6fa2d`), F `#22730` (`86799584bc`), G `#22731` (`6bf6075380`), H `#23193` (`e015d5f28e`, 4-node GB200 R1 E2E `9891533` PASS).
   - **1 Consolidated Follow-Up Draft PR (`#23828`, `wide-ep-ft/follow-ups-all`, `f6bcd6dfcd` on `feat/wide-ep-ft-mvp`, stacked on H):**
     Contains all 3 verified perf follow-ups (`L2-c3` C++ VMM batching, `L2-join-in-loop` fast rejoin gather, `L2-rejoin-io` replacement read-ahead) + clean parameterized fault-injection harness under `examples/wide_ep/fault_tolerance/`. Supersedes `#23521`, `#23668`, `#23753` (fork branches remain untouched as backups).
   - **Orphan Archive Branch on Fork (`arusli-nv/TensorRT-LLM`, branch `wide-ep-ft/handoff-archive`):**
     All text/code/CSV artifacts: `HANDOFF_WIDEEP_FT.md`, `TRANSFER_CONTEXT.md`, `DESIGN.md`, `DESIGN_DOC.md`, `FRIDAY_EOD_HANDOFF.md`, `CHECKLIST.md`, `archive/CHECKLIST_FULL_DEC09.md`, `pr-threads/` (all human reply drafts), `evidence/`, `bench-audit/`, `patches/`, `design-scripts/`, and custom skills (`figures`, `writing`, `slides`, `speaker-notes`).
2. **Portable Tarball (`~/wideep_ft_transfer_2026-12-11.tar.gz`):**
   Everything in `wide-ep-ft/handoff-archive` PLUS the binary docs & decks (`DESIGN_DOC.docx`, `deck.pptx`, `deck_prod.pptx`, `summary_slide.pptx`, `next_steps_slide.pptx`). Copy to laptop / OneDrive / SharePoint via `scp`.
3. **Invention Disclosure:** Anaqua ISF `26-SC-4545` / Disclosure `82022068` — *"Graph-Preserving Failover and Restoration for Expert-Parallel Inference"*.

---

## 2. Immediate Pending User Actions (5 Minutes — No GPU Needed)

1. **Merge `main` PRs:** Ask a write-access reviewer (`brnguyen2`, `chienchunhung`, or `JunyiXu-nv`) to merge `#22535`, `#22506`, and `#22507` (all green & approved).
2. **Add GitHub labels:**
   - `ci: full pre-merge approved` on A–H (`#22600`, `#22674`, `#22675`, `#22676`, `#22729`, `#22730`, `#22731`, `#23193`) + the Consolidated Follow-Up PR.
   - `api-compatible` on the Consolidated Follow-Up PR.
   - Post `/bot run` (spaced ≥60 s apart — Blossom rejects concurrent bursts) on any PR whose last build ran before the label (A, C, D at minimum).
3. **Click DCO "Re-run"** in the GitHub Checks tab on `#23193` (H) and the Consolidated Follow-Up PR (263 commits > DCO app's 250 REST cap; all 263 are signed off).
4. **Paste human review replies** from `pr-threads/` (all fix SHAs already pushed):
   - `chienchunhung`: B (`22674-human-{312,560}.md`), F (`22730-human-{1041,1093,3364}.md`, `22730-22731-human-base_worker-submit.md`), G (`22731-human-{startup-287,supervisor-1045}.md`, `22730-22731-human-base_worker-submit.md`).
   - `brnguyen2`: A (`22600-brnguyen2.md`, 2 optional nits).
   - Resolve the 8 answered automated threads on C (`#22675`).
5. **One scope decision:** H's description ("Behavior change with fault tolerance off") flags two fixes in shared `main` code (`token_ban.py` `min_tokens` across recompute; `runner.py` thinking-budget reset). Decide whether to keep them in the stack or split into a small `main` PR.

---

## 3. Working Style, Engineering Rules & Hard-Won Lessons

Carry these forward to any new workspace or coding agent:

### Core Design & Code Principles
- **Search `main` first and reuse it** (`Distributed`, EPLB host weights, `CUDAVirtualMemoryChunk`, preemption recompute, `StoreDwdpGroup`, metrics). Touch `main` only where a dead/new rank breaks it.
- **Invariant:** `FT off = main`; `FT on, healthy ≈ FT off`. Every new step on a shared path gets a zero-cost "nothing to do" fast path and a feature-off test.
- **Principled fixes only — never workarounds:** one source of truth, no special cases that only make a test pass, no dead code or extra env flags (one flag: `enable_wide_ep_fault_tolerance`).
- **Plain, public-facing naming & comments:** explain code as it stands for a TRT-LLM developer who never saw this project; put rationale/history in PR descriptions, never in code comments.
- **Fixed MVP architecture choices:** fence path only (no CFT); unbacked VMM spare slots; separate authority process; same CUDA graphs; process failures only; restart on same GPU; Node 0 SPOF accepted for MVP.
- **Git & PR hygiene:** DCO sign-off (`git commit -s`), no AI co-author lines, PR title `[None][type] ...`, push only to `fork` (`arusli-nv`), never push to `origin` (`NVIDIA`), never reply to human reviewers via bots.

### Experimentation & Testing Discipline
- **Freeze pass/fail criteria BEFORE collecting data** and review the spec with an independent reviewer; never move goalposts afterwards.
- **Every new test must fail without its fix** (run control vs fix); real GPU proof per behavior, not mocks alone.
- **Interleave A/B arms on the same nodes/rack** (`ABBA` or same-rack side-by-side) and pin tactics; raw numbers read directly from logs before claiming anything.
- **Stop-losses save weeks:** when a lead hits its frozen stop-loss or `NOT-REPRODUCED` (like `RESTORE-SECOND-SLOW`, `POST-RESUME-SLOW`, `L2-PAGEABLE-WARM`, `L2-DEAD-RELEASE`), record exact numbers and close decisively instead of chasing noise.

### Multi-Agent & Autonomous Workflow Lessons (Nov–Dec 2026)
- **Pin CLI versions in autonomous loops:** an auto-update of `cursor-agent` (`2026.12.10-bbb5732`) broke headless `-p --auto-review`; always pin a verified binary path.
- **Event-driven zero-token waiting:** never poll 6-hour CI builds or 60-min GPU jobs inside an LLM loop — use a bash/Python event watcher (`squeue` + `ci_watch.py`) that sleeps at 0 tokens and wakes the agent within minutes on real state changes.
- **Keep living state files tiny (<100 lines):** archive verbose logs periodically via `cp` so fresh agent turns don't waste context tokens.
- **Style authorities for writing/figures/slides:** preserved in `skills/{writing,figures,slides,speaker-notes}/SKILL.md`.

---

## 4. How to Resume on Your New Machine

### Mode A: Without GPU / Cluster Access (Reviews, Merges, Design, Docs)
```bash
git clone git@github.com:arusli-nv/TensorRT-LLM.git
cd TensorRT-LLM
git remote add upstream https://github.com/NVIDIA/TensorRT-LLM.git
git fetch origin wide-ep-ft/handoff-archive
# Extract handoff docs / reply drafts / patches anytime:
git show origin/wide-ep-ft/handoff-archive:HANDOFF_WIDEEP_FT.md > HANDOFF_WIDEEP_FT.md
```
- You can drive PR reviews, CI watching (`ci_watch.py` + `gh`), rebases, `main` merges, blog/slide polishing, and design specs for Phase B/C (TRTLLM-Gen, DeepGEMM, MegaMoE, DeepEP/NVSHMEM/NCCL, Attention TP, Mamba/Eagle rollback, Dynamo Snapshot integration) completely without GPUs.

### Mode B: When You Have GB200 / Slurm Access Again
- Checkout the Follow-Up branch (`wide-ep-ft/follow-ups-all`) or H (`#23193`), build with the current TRT-LLM devel container (matching `origin/main`), and use the parameterized harness in **`examples/wide_ep/fault_tolerance/`**:
  - `run_slurm_failover.sh` (set `CONTAINER_IMAGE`, `MODEL_DIR`, `TLLM_CONFIG`, `MOUNTS`, `OUT_DIR`)
  - Runs `failover_benchmark.py` (`matrix` or `openloop` modes) + `inject_fault.py` + `stream_client.py`.
- Next high-leverage GPU targets (details in `HANDOFF_WIDEEP_FT.md` §5):
  1. Multi-GPU L0 CI on `A–H` once `ci: full pre-merge approved` is attached.
  2. BF16 small-decode fast path with `active_rank_mask` (closes the −3.8% MiniMax-M3.1 low-load gap).
  3. TRTLLM-Gen active-slots-only autotuning & DeepEP/NVSHMEM `BindableCommunication` implementation.
  4. Root-causing the ~80 s vs ~30 s FT replacement weight population gap and NVLink/RAM fast startup.
