# Review of four numeric claims, build 79dc3673bb (Dec 4, read-only)

Recounted from the raw sources; scratch only in $TMPDIR. L = `.wideep-ft-runs/claude/logs`.

## 1. 0 of 1,325,568 requests failed across 47 failovers: HOLDS
- Each fault has its own load file `L/opt2-*-<job>/<case>/<kind><i>.rows.jsonl` (`tools/readout_failover.py:22,134,220`); `total_requests` is that file's row count (`:322`). A cell's crash and node rows show the same total because every load of a case has a fixed size (25,600 = 50 waves x 512), not because one load is counted twice.
- Whole-file recount of all 47 files: 36 pooled faults 979,968 rows, probe 9588756 86,016, scale 9591514 259,584; sum 1,325,568. Every row has ok=true, tok == exp, status 200 and no errors. No two load spans of a case overlap, and every kill lies inside its own fault's span.
- No double counting: 1,325,568 is the unique total. The readout's `failed_requests` is windowed (`readout_failover.py:62-63`), but the not-ok count over the whole files is also 0.

## 2. EPLB-off kill to first token: arithmetic HOLDS; R1 crash BROKEN by selection (1.981 s, n=6)
- Readout values: R1 crash 1.891, 3.342 (`readout-9551779.csv:2-3`), 2.195 (`readout-9588753.csv:2`): median 2.195. R1 node 2.997, 2.987 (`readout-9551779.csv:4-5`), 2.645 (`readout-9588753.csv:3`): 2.987. M3.1 crash 1.598, 1.483 (`readout-9551780.csv:2-3`), 1.717 (`readout-9588754.csv:2`): 1.598. M3.1 node 1.783, 1.763, 1.775: 1.775. All four match `bd_pooled_n3.csv`.
- No other readout CSV holds an EPLB-off crash or node fault on 79dc3673bb at CONC=512 (9551776 and 9553669 are hang-only; 9554907/08 and 9556161/62 are CONC=2048; 9488337 is build 4ee3ae448c).
- Omitted: the scaling run 9591514's DEP16 r1_none is the same cell. Its `dep16/configs/r1-none.yaml` is byte-identical to `opt2-matrix-9588753/configs/r1-none.yaml`; it ran build 79dc3673bb at conc 512 with ISL/OSL 1024 (`dep16/r1_none/summary.json`), 16 GPUs on 4 nodes, with 3 crash faults (ranks 5, 9, 13). `readout_failover.py`, run on it through a $TMPDIR symlink, gives kill to first token 2.011 / 1.951 / 1.918 s (kill to commit 1.543 / 1.663 / 1.610), the same as `scale_summary.json`.
- With those faults, R1 crash = the median of 6 = 1.981 s (1.891-3.342). The n=3 value of 2.195 s is the single bd fault, sitting between 1.891 and the 3.342 rank-8 outlier. R1 node, M3.1 crash and M3.1 node have no omitted faults and HOLD.

## 3. Healthy cost, R1 with EPLB offline: HOLDS (rounding nit)
- `opt-3arm-r1-offline-g16-{9587697,9591467}/summary_3arm.json`, `C/A` `pair_deltas_pct`. 32/GPU: [-1.07,-0.36,-0.86,-1.47] + [1.10,-0.00,-1.05,-1.16], mean -0.609. 128/GPU: [-0.48,0.30,0.60,-1.42] + [0.08,-1.11,-0.63,1.26], mean -0.175. From the unrounded per-arm runs the means are -0.607 and -0.1747; the second rounds to -0.17, not -0.18.
- 12 cells (`FINAL_RUNS`, `design/slides/figs/healthy_cost.py:49-52`, existing summaries only): min -1.510 (r1 online, 32), max +1.490 (m31 online, 32), as claimed.
- Sign: C = `02_C_ft_fence` and A = `01_A_default_fence`. For 9587697 at 32/GPU, pair 1 is (48963.04 - 49491.06) / 49491.06 = -1.07% = `pair_deltas_pct[0]`, and every pair delta in all 10 summaries recomputes as (C-A)/A. Negative means fault tolerance is slower.
- Caveat: 9588347 (r1 none) and 9591468 (r1 online) are still RUNNING (sacct), so 4 of the 12 cells, including the -1.51% minimum, rest on one job (n=4). The range is a snapshot.

## 4. R1 restore totals and untimed share: HOLDS
- `opt2-scale-9591514/dep{8,16,32}/r1_none/restore_lines.txt`, generations 1, 3, 5 (one line per survivor: 7, 15, 31). Per-fault median totals: DEP8 1824/2097/2150, mean 2023.7; DEP16 1218/1553/1517, mean 1429.3; DEP32 1139/1094/1091, mean 1108.0. Untimed per survivor (total minus KV cache shrink, remap, back, load, install and rearm), median over survivors: 650/655/681 (mean 662.0); 155/151/155 (153.7); 76/84/81 (80.3). No survivor has a negative untimed time or back op > back. Median total minus the sum of the phase medians gives 661.3/154.7/79.7 instead, so state that the per-survivor method is used.
- Code at 79dc3673bb: one `_PhaseTimer` per install (`rank_failure_recovery.py:713`), then `_prepare_install`, `_gather_rank_state` and `_restore` in that order (`:717-719`). `prepare` ends at `:757` and `request gather` at `:780`, before `_restore` starts the total's clock (`started_s`, `:871`; logged at `:929-932`), so both are outside the total.
- Inside the total: KV cache shrink (`:897`), remap (`:903`), rearm (`:927`), and back, back op, load and install, which `restore_lost_experts` writes into `timer.times_ms` (`eplb_expert_restore.py:935-969`). `back` runs from `:935` to `:946` and `back op` from `:943` to `:945`, so back op is nested in back. Back, load and install run in sequence (`_phase_done` assigns and restarts the clock, `:327-332`; no threads). No other timed phase lies inside the total.
- The untimed part is work outside every phase: `wait_for_release`, the restore plan, `_mark_rank_health`, `_active_group` (moe_a2a_workspaces, expert_staging), the fit check, the `_install_step_done` calls, the KV cache shrink context exit and the restore's bookkeeping before `:935`.
