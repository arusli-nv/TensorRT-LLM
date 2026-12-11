# Personal Cold-Start & Full-Context Manual — Wide-EP Fault Tolerance (Dec 11, 2026)

*Author: Andrew Rusli (`arusli@nvidia.com`). Dense, zero-omission personal continuity manual for cold-starting on a **completely blank cluster** (this one or a new one) with zero local files. Saved in: (1) Cursor personal store, (2) fork branch `arusli-nv/TensorRT-LLM@wide-ep-ft/handoff-archive`, (3) `~/wideep_ft_transfer_2026-12-11.tar.gz`.*

---

## 1. Cold-Start From Zero on a Blank Cluster (Copy-Paste)

```bash
# 1. Clone NVIDIA/TensorRT-LLM and wire your fork safely (NEVER push to NVIDIA origin!)
git clone git@github.com:NVIDIA/TensorRT-LLM.git
cd TensorRT-LLM
git remote set-url --push origin no_push
git remote add fork git@github.com:arusli-nv/TensorRT-LLM.git

# 2. Lustre-friendly git config (prevents multi-minute uid-0 stat stalls)
git config core.checkStat minimal
git config fetch.prune true

# 3. Fetch your active branches + the complete handoff archive (docs, CSVs, SVGs, patches, skills)
git fetch fork wide-ep-ft/handoff-archive wide-ep-ft/H-follow-ups wide-ep-ft/follow-ups-all fix/mla-order-barrier-race

# 4. Extract the full archive locally into a working folder (no need to checkout the orphan branch)
mkdir -p .wideep-ft-handoff
git archive fork/wide-ep-ft/handoff-archive | tar -C .wideep-ft-handoff -xf -
ls -la .wideep-ft-handoff   # HANDOFF_WIDEEP_FT.md, DESIGN.md, DESIGN_DOC.md, evidence/, design-data/, arch-diagrams/, pr-threads/, patches/, skills/

# 5. Check out the latest full stack (H + perf follow-ups + parameterized failover benchmark harness)
git checkout -b work/wide-ep-ft fork/wide-ep-ft/follow-ups-all

# 6. Restore custom skills if using Claude/Cursor on the new cluster
mkdir -p .claude/skills
cp -a .wideep-ft-handoff/skills/* .claude/skills/

# 7. Restore binary decks & docs from your tarball (after scp from laptop/OneDrive)
# tar -xzf wideep_ft_transfer_2026-12-11.tar.gz
```

### Container, Build, & Run on Any GB200/NVL72 Slurm Cluster
1. **Pick a container image matching the base commit** (on `678cdbf0ee` we used `nvcr.io/nvidia/tensorrt-llm/devel:1.4.0rc3.dev202611050315`; **always move the devel image with every rebase**!).
2. **Required hardware/driver mounts on GB200/GB300 NVL72:**
   - `/dev/nvidia-caps-imex-channels` (MNNVL / IMEX; required for multi-node NVLink)
   - `/dev/gdrdrv` + `export ENROOT_ALLOW_DEV=yes` (GDRCopy for CDMM / R580+ driver when online EPLB writes GPU weights from host threads)
   - `--segment=<N>` on multi-node Slurm jobs (`SwitchType=switch/nvidia_imex` — an IMEX channel per job; without `--segment=<N>`, MNNVL fails across NVL72 domains!)
   - `tmpfs:/dev/shm:size=640G` (or verify `/dev/shm` > 400 GiB/node for DeepSeek-R1 online EPLB host copies)
   - Transparent HugePages: `cat /sys/kernel/mm/transparent_hugepage/enabled` must be `madvise` or `always` (never `never`, else `madvise(MADV_HUGEPAGE) failed`).
   - NUMA binding if GPU memory is exposed as OS NUMA nodes (CDMM off): `numactl -m 0,1 <cmd>` so host allocations don't spill into HBM.
3. **Run the built-in multi-node failover benchmark** (in `fork/wide-ep-ft/follow-ups-all`, PR `#23828`):
   ```bash
   sbatch -N 4 --gpus-per-node=4 --segment=4 --time=01:30:00 \
     --export=ALL,CONTAINER_IMAGE=/path/to/trtllm.sqsh,MODEL_DIR=/path/to/DeepSeek-R1-FP4 \
     examples/wide_ep/fault_tolerance/run_slurm_failover.sh
   ```
   - 1-kill smoke: add `,EXTRA_DRIVER_ARGS="--kinds crash,node --kills 1 --settle-s 60 --cycle-s 300"`.
   - Open-loop cascading stress: add `,MODE=openloop`.
4. **C++ Build + Unit Tests:**
   - Build ONCE per batch of C++ changes (`cmake --build cpp/build_RelWithDebInfo --target ...` or `python3 scripts/build_wheel.py`).
   - Always pass `PYTHONNOUSERSITE=1` inside containers so login-node `~/.local` packages never shadow container packages!
   - Always run `python3 -m` / tests from a neutral working directory (not repo root if repo root has stale `.so` files that beat `PYTHONPATH`).
   - Always set `ccache`, `XDG_CACHE_HOME`, `TRTLLM_CACHE_DIR` to a fast writable cache directory.
   - Pin autotuner tactics (`TLLM_AUTOTUNER_CACHE_PATH=/path/to/tactics.json`) for every performance comparison!

---

## 2. Exact GitHub & Off-Cluster Map (Verified Dec 11, 2026)

### Open PRs on `NVIDIA/TensorRT-LLM` (13 Total — 13/13 `MERGEABLE`)

| Group | PR | Branch (`arusli-nv`) | Head SHA | Status (Dec 11) | Remaining Action |
|---|---|---|---|---|---|
| `main` | `#22535` | `fix/bench-client-sse-error` | `0a7aede15e` | Approved, L0 72614 **SUCCESS** (5,962/0) | Reviewer merges |
| `main` | `#22506` | `ft/combined-adp-disagg` | `9a7f5e787f` | Approved, conflict resolved Dec 11 (`test_overlap_admission_lifetime.py`), CI `#90987` running | Merge once `#90987` passes |
| `main` | `#22507` | `ft/combined-runtime` | `7227d4c34e` | Approved, L0 75560 **SUCCESS** (87 stages, 0 failed) | Reviewer merges |
| `main` | `#23830` | `fix/mla-order-barrier-race` | `89efc3bfe9` | Draft (standalone PrimTS FP8 MLA decode deadlock fix + vendor patch refresh), Actions green, CI `#90985` running | Undraft & route to PrimTS/attention owners |
| MVP A | `#22600` | `wide-ep-ft/A-flag-ft-all-to-all` | `102cac8c16` | Approved, L0 73921 **0 failed** (10,445/0) | Add `ci: full pre-merge approved`; 2 optional `brnguyen2` nits |
| MVP B | `#22674` | `wide-ep-ft/B-eplb-spare-slots` | `85c2300fe9` | Approved, L0 75506 **0 failed** (166,991/0) | Add label; post 2 `chienchunhung` replies (fixes already pushed) |
| MVP C | `#22675` | `wide-ep-ft/C-membership` | `505d0c386a` | Approved, L0 73958 **0 failed** (754/0), **0 unresolved threads** | Add `ci: full pre-merge approved` |
| MVP D | `#22676` | `wide-ep-ft/D-mnnvl-membership-memory` | `7d8cf8b1c7` | Approved, L0 73957 **0 failed** (129/0), **0 unresolved threads** | Add `ci: full pre-merge approved` |
| MVP E | `#22729` | `wide-ep-ft/E-node-supervisor` | `72deb6fa2d` | Draft, approved, L0 75503 **0 failed** (167,975/0), **0 unresolved** | Undraft + add label |
| MVP F | `#22730` | `wide-ep-ft/F-failover-rejoin` | `86799584bc` | Draft, L0 75504 **0 failed** (168,504/0) | Post 4 `chienchunhung` replies (fixes pushed) + add label |
| MVP G | `#22731` | `wide-ep-ft/G-serving-multinode-docs` | `6bf6075380` | Draft, approved, L0 75564 **0 failed** (168,772/0) | Post 3 `chienchunhung` replies (fixes pushed) + add label |
| MVP H | `#23193` | `wide-ep-ft/H-follow-ups` | `e015d5f28e` | Draft, L0 75510 **0 failed** (168,870/0) + 4-node R1 E2E `9891533` PASS | Add label; click DCO "Re-run" (>250-commit cap); decide if `token_ban.py`+`runner.py` stay in H or split to `main` |
| Follow-up | `#23828` | `wide-ep-ft/follow-ups-all` | `f6bcd6dfcd` | Draft, L0 75735 **SUCCESS / 0 failed**, `api-compatible` PASS | Supersedes closed `#23521`, `#23668`, `#23753`; click DCO "Re-run" (>250-commit cap); cherry-pick/merge after H |

### Fork (`arusli-nv/TensorRT-LLM`) — 15 Branches Total (Clean)
- `main` (synced to upstream `586034bace`)
- The 13 active PR branches above
- `wide-ep-ft/handoff-archive` (orphan branch holding all text/CSV/SVG/patch/script/skill artifacts)
- Tags kept as read-only historical anchors: `archive/phase1`, `archive/v5-final`, `archive/evidence-2026-11-18`, `archive/phase2-pre-pr`, `archive/notes`

### Other Off-Cluster Anchors
- **Portable Tarball:** `~/wideep_ft_transfer_2026-12-11.tar.gz` (~44 MB, 321 files — entire `handoff-archive` + all 8 `.docx`/`.pptx` decks: `DESIGN_DOC.docx`, `deck.pptx`, `deck_prod.pptx`, `summary_slide.pptx`, `next_steps_slide.pptx`, `future_work_appendix.pptx`, `comparison_vllm_sglang_4row.pptx`, `wideep-ft-ref-dec5.pptx`). **Copy off cluster via `scp`!**
- **Invention Disclosure:** Anaqua ISF `26-SC-4545` / Disclosure `82022068` — *"Graph-Preserving Failover and Restoration for Expert-Parallel Inference"*.

---

## 3. Master Catalog of Mistakes We Hit & How to Never Repeat Them

### A. Cluster, Slurm, & Container Traps
1. **Editing files while a job reads them (Nov 9):** Refreshing the test worktree or editing Python/scripts while Slurm jobs ran voided 2 jobs. **Rule:** Jobs archive/copy their exact commit SHA into node-local `/tmp/<tree>-<jobid>` at startup; never touch files a running job reads.
2. **Stale spike hooks / wrong CLI flags (Nov 9):** Wrong `trtllm-bench` flag wasted 12 runs; two stale spike hooks wasted 2 S2 jobs. **Rule:** Always run `py_compile`, `bash -n`, symbol-check hooks against HEAD, and run a 1-request smoke of the exact command before launching multi-node packs.
3. **1-node short jobs & idle reaper:** Short QOS on oci-hsg had a 4-GPU min, 2-slot cap, 120-min wall limit, and an idle reaper. **Rule:** Pack multiple 4-node experiments per job to amortize 4-min model loads; always set `--segment=<N>` for multi-node MNNVL; never submit duplicate short/normal twin jobs without cancelling the sibling (`scancel <id>`).
4. **Stale `/dev/shm` EPLB segments:** Crashed runs leave `/dev/shm/moe_shared_*` or custom `TRTLLM_EPLB_SHM_NAME` files behind, causing bus errors or stale mappings on the next run. **Rule:** Always set unique `TRTLLM_EPLB_SHM_NAME="trtllm_ft_${SLURM_JOB_ID}"` and clean `/dev/shm` before & after server runs.
5. **MPI env leakage into independent 1-rank worlds:** Slurm/PMIx/OMPI env vars (`OMPI_COMM_WORLD_*`, `PMIX_*`, `PMI_*`) make each rank think it's in a shared MPI world instead of a 1-rank world. **Rule:** Explicitly `unset OMPI_COMM_WORLD_RANK OMPI_COMM_WORLD_SIZE OMPI_COMM_WORLD_LOCAL_SIZE` (and `PMIX_*`/`PMI_*` in bare python probes) before launching `_llmapi_node_supervisor`.
6. **Package shadowing inside containers:** `python3 -m` / `-c` puts CWD ahead of `PYTHONPATH`, and `~/.local` user-site packages shadow container wheels. **Rule:** Always export `PYTHONNOUSERSITE=1` and `cd` into a run directory outside the checkout root.
7. **Wheelhouse pin incompatibility (`quack-kernels`):** Frozen `quack-kernels==0.5.0` broke `cutlass-dsl 4.8.0` (`cute.core.ThrMma`, probe `9478009`); the container's `0.6.2` worked (`9478083`). **Rule:** Verify imports (`fmha_sm100*`, `tensorrt_llm._wide_ep_fault_tolerance`) on node 0 immediately after setup before starting servers.
8. **Lustre metadata stalls:** Unbounded `du`/`find`/`ls -lR`/sequential `rm -rf` across 10 worktrees (260k files) took ~56 minutes! `git status` without `core.checkStat minimal` stalled agents for minutes. **Rule:** Set `core.checkStat minimal`, avoid multiple giant worktrees on Lustre (use git plumbing or `/tmp` sparse checkouts for quick conflict fixes), wrap Lustre scans in `timeout`, and parallelize deletions when cleaning.
9. **Cursor/Claude sandbox stalls on huge checkouts:** Sandboxing scanned all 26k checkout files (2–4 min/cmd) and blocked Slurm. **Rule:** Use unsandboxed execution (`all`) with Auto-review policy when on huge Lustre repos.

### B. Technical & Engineering Gotchas in Wide-EP FT
1. **PrimTS FP8 MLA Decode Deadlock (NOT an FT bug — real `main` bug!):** Under heavy serving load on GB200, intermittent decode hangs showed softmax warp group 0 blocked on named barrier 5 and group 1 on barrier 6. Root cause: missing TAIL sync at work-tile boundaries in `prims_ts/kernels/mla_decode/throughput_2cta/`. Fixed in `#23830` (`89efc3bfe9`). **If you see FP8 MLA decode hangs on `main` before `#23830` merges, apply `#23830` first!**
2. **Vendor-sources lock (`3rdparty/vendor_sources.lock.yaml`):** Directly editing vendored trees (`prims_ts`, `kimi_k3_kda`, `openengine`, `sana-sol-attn`) FAILS pre-commit (`vendor-sources-check`). **Rule:** Always use `python3 scripts/vendor/manage.py patch <vendor> refresh` (or `export` + `pin` for upstream PRs); never hand-edit digests.
3. **EPLB `oldRankExpertIds` race & shutdown deadlock (`#22674` review):** `end_iter()` can return before the EPLB worker thread swaps `oldRankExpertIds` (`getOldRankExpertIds()` is lock-free), and `MoeLoadBalancer::shutdown()` hung forever if a forward exited before handing a layer back to CPU (`waitCpuStage`). Fixed via `check_slots_writable()` before `current_placement()` and `abandon_iterations()` before C++ `shutdown()` once `iter_id > 0`.
4. **Recompute edge cases (`#22730` & `#22731` review):**
   - `reset_for_recompute` resets `py_orig_prompt_len` to the replayed prompt length → broke `min_tokens` (re-banned EOS!). Fix: count from C++ `orig_prompt_len` (`token_ban.py`). *(Watch out: `penalties.py:321-323,409` also uses `py_orig_prompt_len` — check if penalty behavior across recompute matters later.)*
   - Stateful logits processors (thinking budget `_end_progress`) already advanced on a discarded step → fixed via `RequestStatefulLogitsProcessor.reset_request` opt-in before context steps.
   - `base_worker.py` `submit()` / `resubmit()` window between engine enqueue and storing the backend ID → fixed via `_enqueue_in_progress()` span waited on by `outstanding_requests()` (keeping LoRA prep outside the span).
   - Streamed multi-prompt batch error emitted premature `[DONE]` → fixed so only `generator_wrapper` sends the single terminal `[DONE]`.
5. **CUDA vs NVML device ordering (`#22731` review):** Numeric index from `CUDA_VISIBLE_DEVICES` can disagree with NVML order. Fixed by listing CUDA UUIDs once in a context-free child process via dedicated pipe, querying NVML by UUID, and rejecting `CUDA_VISIBLE_DEVICES`/`CUDA_DEVICE_ORDER` inside `env_overrides`.
6. **Checkpoint fingerprint drift (`#22731` review):** Hashing only `config.json` missed swapped/truncated shards. Full SHA-256 over 0.4–1.3 TB takes 4–14 min. Sweet spot implemented: hash every non-hidden top-level JSON + name, size, first 1 MiB, and last 1 MiB of every weight file reported by the built-in HF loader (both target + draft model).
7. **MiniMax-M3.1 + DSpark config traps:** Must use built-in model (not `modeling_v2: require` / MegaMoE), `moe_config.backend: CUTEDSL`, `sparse_attention_config: {algorithm: minimax_m3, implementation: msa}`, `enable_block_reuse: false`, and `max_seq_len > 4096` (above DSpark's 4096 sliding window so draft KV joins target's KV manager — separate draft KV managers are refused by FT).
8. **Low-load MiniMax-M3.1 healthy gap (−3.8% at 4 req/GPU):** Caused solely because the small-decode BF16-combine fast path lacks `active_rank_mask` support and is turned off under FT. Don't confuse this with generic FT overhead (R1 at 128 req/GPU is 0.0%).
9. **Standard `benchmark_serving` hides stream failures:** Upstream OpenAI streaming client ignores SSE `{"error": ...}` events and stops at the first `[DONE]`, reporting aborted streams as "short successes"! Always use `#22535` or `examples/wide_ep/fault_tolerance/stream_client.py` for failover measurements.
10. **Supervisor 600 s restart-budget trap in benchmarks:** `_llmapi_node_supervisor` gives up on a rank if 3 replacements exit within 600 s of starting. In multi-kill benchmarks (`k<N>` sweeps), rotate victim nodes so each replacement serves ≥600 s before being killed again!
11. **All-to-all protocol pins:** Keep `TRTLLM_NVLINK_ONE_SIDED_A2A_SYNC_PROTOCOL=fence` and `TRTLLM_NVLINK_ONE_SIDED_A2A_FORCE_CFT=0` (CFT is explicitly out of scope).
12. **Dead ends NOT to retry (all GPU-proven closed):**
    - `L2-PAGEABLE-WARM` (`9796819`): pre-warming pageable host weights fails Gate 4 offline; keep H's page-locking path.
    - `L2-DEAD-RELEASE` (`9814268`): backgrounding `cuMemRelease` still contends on global CUDA driver lock.
    - `POST-RESUME-SLOW` (`9831784`): not Python GC (0 GC pauses ≥20 ms); split across ranks in `HOST:forward`.
    - `RESTORE-SECOND-SLOW` (`9885716`): per-chunk `stream.synchronize()` in `_stage_slots` was 0.98× vs 1.00× (not reproduced; rack noise).
    - `AREA4-1` (`9716475`): flushing response thread before `os._exit` is a no-op because `main`'s `_broadcast_event_loop_error` (`base_worker.py:1597-1693`) never enqueues onto `ipc_batched`.
    - `POP-NUMA`: Linux automatic NUMA balancing is already off on GB200 nodes.
    - `KV-SHRINK` chunking (`9804152`, `9814349`): `impl.resize` is linear in bytes (`OWN-WORK`); needs C++ profiling inside `VirtMem::shrink`/`submitMigrationBatch`.
    - MNNVL unmap floor (~482 ms on 1 survivor, `9804152`): intrinsic to current CUDA driver MNNVL unmap sync.

### C. Git, GitHub, & CI Gotchas
1. **GitHub Probot DCO 250-commit cap:** Any PR with >250 commits (H `#23193` = 263, Follow-Up `#23828` = 269) fails Probot DCO automatically because REST returns max 250 commits and the GraphQL fallback flakes. Fix: verify all commits are signed locally (`git log --format='%H %G? %(trailers:key=Signed-off-by,valueonly)'`) and click **DCO "Re-run"** on GitHub (or wait until A–G merge into `feat/wide-ep-ft-mvp`).
2. **`Check LLM API Compatibility Label`:** Any PR whose diff touches `llm_args.py` / API reference files MUST carry `api-compatible` (or `api-breaking` + `BREAKING` in title). Stacked PRs (`#23828`) inherit A–H's diff against `feat/wide-ep-ft-mvp`, so they also need `api-compatible`!
3. **`gh pr edit --add-label` broken with older `gh` CLI:** Fails with `Projects (classic) is being deprecated`. Workaround: use REST API: `gh api repos/NVIDIA/TensorRT-LLM/issues/<PR>/labels -f 'labels[]=api-compatible'`.
4. **Pre-commit hooks & DCO:** Always commit with `git commit -s` (never manually type `Signed-off-by` or co-author lines). If pre-commit reformats files (`ruff-format`), re-stage and re-run `git commit -s` (never `--amend` a failed commit). If `~/.cache/pre-commit` is read-only in a sandbox, copy it to `$TMPDIR/pre-commit-home` and pass `PRE_COMMIT_HOME=$TMPDIR/pre-commit-home`.
5. **Serving schema & golden manifest hooks:** Any change to `BaseLlmArgs`/`TorchLlmArgs` requires `python3 scripts/generate_llm_args_golden_manifest.py`; any serving YAML schema change requires `python3 scripts/generate_trtllm_serve_schemas.py` + `pytest -m cpu_only tests/unittest/llmapi/test_trtllm_serve_config_schemas.py`.
6. **Blossom CI `UNSTABLE` on `feat/wide-ep-ft-mvp` PRs:** Does NOT mean failed tests! Check test count (`0 failed`) — `UNSTABLE` occurs whenever `ci: full pre-merge approved` is missing and multi-GPU stages are skipped.
7. **Token & agent hygiene (from Nov 12–24 54B-token lesson):** Keep living state files tiny (<100 lines); archive verbose logs; use cheap models for mechanical/log work; never run >2–3 tracks in parallel; never run `sleep`-poll loops (use background watchers or event-driven triggers); always verify every agent claim against actual code/logs before acting.

---

## 4. Key Architecture Invariants & File Pointers (At H `e015d5f28e`)

| Subsystem | Key Files | Core Invariant |
|---|---|---|
| Config & allowlist | `tensorrt_llm/_wide_ep_fault_tolerance.py` | `SUPPORTED_ARCHITECTURES`, FT-off = `main`, refuses non-HF loaders & `CUDA_VISIBLE_DEVICES` in `env_overrides` |
| Membership & Authority | `tensorrt_llm/_torch/distributed/membership/{authority.py,startup.py,host_exchange.py,FAULT_TOLERANCE_DEVELOPER_GUIDE.md}` | 1-rank MPI worlds; 2-barrier `PROPOSE→INSTALL→COMMITTED` monotonic generations; wait-for-graph hang detection (60 s); 8-byte epoch packets (`0` tears / 166B packets) |
| All-to-all & Abort | `tensorrt_llm/_torch/moe/fused_moe/communication/{execution_state.py,nvlink_one_sided.py}`, `cpp/tensorrt_llm/kernels/moe/communication/moeAlltoAllKernels.h` | Fixed-VA `active_rank_mask` (4×64-bit), delayed pinned-host `abort` poll (`kAbortPollCycles`), single end-of-step `check_incomplete_rounds()` (+3.5 µs GPU), VMM remap on membership change for late-write fencing |
| VMM Spare Slots & EPLB | `cpp/tensorrt_llm/runtime/moeLoadBalancer/unbackedSlotMemory.{h,cpp}`, `tensorrt_llm/_torch/moe/fused_moe/eplb_expert_restore.py` | Unbacked VA spare slots (~42 MiB scratch while healthy); shrink KV → map freed physical pages → restore from host RAM → rewrite slot table in place |
| Recovery & Recompute | `tensorrt_llm/_torch/pyexecutor/rank_failure_{recovery,model_load,memory}.py` | Full preemption-path recompute (2–6 s); `orig_prompt_len` for `min_tokens`; `RequestStatefulLogitsProcessor` opt-in reset; `_enqueue_in_progress()` span in `base_worker.py` |
| Supervisor & Health | `tensorrt_llm/llmapi/_llmapi_node_supervisor.py`, `tensorrt_llm/serve/fault_tolerance_health.py` | Per-node supervisor restarts failed ranks on same GPU (NVML queried by CUDA UUID); `/fault_tolerance_status` JSON endpoint |
| Follow-up Perf (`#23828`) | `unbackedSlotMemory.cpp`, `rank_failure_recovery.py`, `deepseek_v3_weight_mapper.py`, `examples/wide_ep/fault_tolerance/` | VMM `setBacked` segment batching (−350 ms), fast rejoin gather (212→2 ms), replacement load-plan read-ahead (251→118 s load), parameterized Slurm failover harness |

---

## 5. Immediate Pending Checklist (No GPU Needed)

1. **`scp ~/wideep_ft_transfer_2026-12-11.tar.gz` off cluster** to your laptop / OneDrive before cluster access ends.
2. **Wait for `#22506` (`#90987`) and `#23830` (`#90985`) CI to finish**, then ask a write-access reviewer (`brnguyen2`, `chienchunhung`, or `JunyiXu-nv`) to merge `#22535`, `#22506`, and `#22507`.
3. **Post the 11 human review replies** (`#22600` ×2 `brnguyen2`, `#22674` ×2, `#22730` ×4, `#22731` ×3 `chienchunhung` — all code fixes already pushed and L0-verified).
4. **Attach `ci: full pre-merge approved`** on `A–H` (`#22600`–`#23193`) and click **DCO "Re-run"** on `#23193` & `#23828`.
5. **Undraft `#23830`** (standalone PrimTS FP8 MLA decode fix) and ping PrimTS/attention owners for review.
