# Notes fold proposal for the five held switches (Dec 4 05:26 PT; updated by worker r97 before 06:03, by r98 at 06:23 and by r99 at 07:12; switches 1, 3 and 5 applied, 2 and 4 held)

r97 changes (lead 05:41):
- Threshold wording replaced by measured ranges (`USER_VALUES.md:43`).
- R1 offline is n=8 with 9591467.
- Switch 3 is 29 words.
- Switch 4 uses the verified slot rule. It is a Q&A EXTRA, so the lead decides whether doc-proposals #25 suits
  `USER_VALUES.md:44`, which keeps JIT recompile notes out of the docs.
- Switch 2 has the n=3 medians (a median 1.6 to 3.0 seconds) and the fault count (47, every source named), both
  checked against raw readouts. Reviewer 7fbd6bac (`L/bench-audit/r97_claims_review.md`) confirmed 1,325,568 unique
  request rows, all ok, so no request is counted twice.

r98 changes (lead 05:56):
- Switch 3 and the T:881-882 job fix are applied to talk.py, and deck.pptx was rebuilt at 06:17. Switch 3 uses
  the readout's kill to commit, 2.16, 1.61 and 1.33 s, not the scaling driver's 2.75, 2.03 and 1.55 s.
- R1 off is n=8 with 9588347, so switch 1 is waiting only on 9591468, R1 online.
- Job 9588755's raw log is now read (switch 4 sources).

Each switch lands in one deck build together with its chart re-render. Every quoted old text is in talk.py today, and every number was recomputed from the raw file cited. W = `.wideep-ft-runs/claude`, L = `W/logs`, T = `W/design/slides/talk.py`. Across all five switches the main path gets about 10 words shorter, so the talk stays at time. Slides 12-14 are untouched, and the DeepSeek-R1 KV cache loss stays out of the main path.

## 1. Healthy cost on `model_svg()` (main path and EXTRA; re-render figs.healthy_cost: yes)
- APPLIED Dec 4 07:09 by worker r99 (deck rebuilt 07:09:46, judge started 07:09:55), with every number recomputed at
  07:00 from `final_deltas()` after adding 9597987, 9597988 and 9598067 to `FINAL_RUNS`: R1 n=8 in all three modes,
  MiniMax n=8 off, 6 online, 4 offline. The slide now says 0 to 1.3% at 32 and 128 per GPU (largest cost R1 off at 32,
  1.26%), R1 at 32 pays 0.6 to 1.3%, and 128 costs at most 0.7%. Summary, T:181 and the lifecycle slide say 0 to 1.6%,
  the doc's figure that includes 4 per GPU. The EXTRA has three bullets: n and jobs, the R1 online outliers, and the
  out-of-the-box comparison. The "all faster" MiniMax bullet was dropped, since 9598067's pairs are -0.05 and -1.01.
  The figure clips lines at the axis with an arrow and prints 0.0% for a mean that rounds to zero.
- R1 online at 128 per GPU: 9591468's pair 1 is +18.30% (its 01_A ran 81,684 tok/s against 96.4k-97.8k), which lifts
  the cell to +1.51%. Without it the cost is 0.89% (n=7). Kept per the method fixed before the data. The EXTRA states
  both, and whether to drop it is the user's call. After judge WORSE verdicts at 07:13 and 07:16, the main path says
  "at most 0.9%" at 128 per GPU, true either way, and "The line through each dot spans every pair." The summary's
  GSM8K clause is "moved by at most 0.2 points" (`evidence/final2-digest/gsm.csv`, means -0.175 to +0.123).
- Superseded at 07:29 (worker r100, lead 07:09). 9591468 left FINAL_RUNS as a faulty run, replaced by reruns 9600747
  and 9600748. The slide and doc use 9587698 alone for R1 online until those pass: 0 to 1.5%, R1 at 32 pays 0.6 to
  1.5%, at most 0.7% at 128. The outlier bullet is gone.
- 9598190 (M3.1 offline, 0 of 20,480 failed) joined FINAL_RUNS at 07:17. MiniMax offline is now -0.73% and -0.24%
  (n=6), so every cell has 6 to 8 pairs, and the doc's table and n bullet follow.
- 9599242 (M3.1 online, 0 of 20,480 failed, no stalled arm) joined FINAL_RUNS at 07:36 (worker r100). MiniMax online
  is now +0.52% and -0.57% (n=8). Every talk claim still holds (0 to 1.5%, R1 at 32 pays 0.6 to 1.5%, at most 0.7%
  at 128, MiniMax online faster at 32), so only the chart and the doc's table and n bullet change.
- Code: `W/design/slides/figs/healthy_cost.py:44-45`, `return full_svg()` becomes `return model_svg()` (:75). The preview `L/paste/draft_healthy_cost.png` matches the current data.
- Recheck first. 9591467 landed at 05:29 (R1 offline, n=8) and 9588347 at 06:16:59 (R1 off, n=8), both pooled below. 9591468 (R1 online) and the M3.1 s3/s4 runs are still running or queued. `final_deltas()` pools each one as soon as its `summary_3arm.json` exists, so recompute every range below from it at fold time. No text uses a threshold: each number is a measured mean or range (`USER_VALUES.md:43`), and n per cell is stated in the EXTRA.
- Sources: all 12 cells recomputed at 05:15 from `L/opt-3arm-<model>-<mode>-g16-<job>/summary_3arm.json`, key `loads[load].output_throughput["C/A"].pair_deltas_pct`, at L83 (32 per GPU) and L245 (128) in the R1 files and at L51 and L183 in the MiniMax files. The jobs come from `healthy_cost.py:49-51`, and the cells equal `healthy_cost_6cell.md:16-27`. Every arm runs protocol `fence` (`overnight_anomalies.md:212`), so "same all-to-all path" holds.

Healthy-cost slide (slide 26, T:567), main path. T:568-576 change and T:577-579 stay.
- T:568-570 old: "On the final build with EPLB off, fault tolerance costs 1.3 to 1.6% of throughput at 4 requests per GPU, where latency matters, against default on the same all-to-all path." New: "While healthy, fault tolerance costs 0 to 1.5% of output throughput against default TensorRT-LLM on the same all-to-all path, for both models and every EPLB mode." The largest cost is 1.51% (r1-online-9587698 L83), and every mean lies between -1.51 and +1.49%; "0" covers the cells where fault tolerance was faster.
- T:571-572 old: "At 128 requests per GPU, which saturates the GPUs, that cost is 0.4% on DeepSeek-R1 and 1.4% on MiniMax." New: "At 32 requests per GPU, DeepSeek-R1 pays 0.6 to 1.5%. At 128, which saturates the GPUs, the cost is at most 0.7% on both models." R1 at 32 is 1.26% (9587696 and 9588347, n=8), 0.61% (9587697 and 9591467, n=8) and 1.51% (9587698, n=4), at L83. At 128, R1 is 0.10 (n=8), 0.17 (n=8) and 0.69% (n=4, L245) and MiniMax -0.14, 0.06 and 0.42% (L183).
- T:573-574 old: "Each dot is the mean, its line spanning every measurement. EPLB off is the final build, four pairs on two node sets, run forward and then in reverse to reduce run-order drift." New: "Each dot is the mean over pairs of default and fault tolerance on the same nodes, run forward and then in reverse to reduce run-order drift." Each job is one node set ordered A C C A (`healthy_cost.py:48`), and the R1 jobs run A C C A A C C A (`overnight_anomalies.md:66`).
- T:575-576 old: "Offline and online EPLB come from an earlier build and cost about the same, so the cost doesn't depend on the EPLB mode." New: "The EPLB mode changes the cost little. MiniMax with online EPLB at 32 per GPU even ran 1.5% faster with fault tolerance, which we count as no cost, not a gain." The +1.49% is from 9593173 and 9593175 at L51, and the verdict is `overnight_anomalies.md:217-219`.

Healthy-cost EXTRA, T:581-601: seven bullets become three.
- New first bullet: "Each cell has 4 to 8 pairs on the final build, from one to four node sets, and no failed request, jobs in figs/healthy_cost.py. An R1 job gives four pairs and a MiniMax job two. DeepSeek-R1's long online line at 32 per GPU is a fast default run and a slow fault-tolerant one, both unexplained." n = 8 for R1 off and offline and 4 for every other cell at 06:20 (`healthy_cost_6cell.md:16-27`); write the n at fold time. No request failed, since the assert at `healthy_cost.py:66-67` passes on all eleven summaries. The outlier cases are `overnight_anomalies.md:70, 76, 79, 85-88`.
- New second bullet: "MiniMax's four online pairs at 32 per GPU were all faster, by 0.6 to 2.3%. Slots, MoE backend, tactics and protocol match, but the fault-tolerant build also changes all-to-all and CUDA graph code." The pairs are +0.57 to +2.31% (9593173 and 9593175 at L51). The comparison is from `overnight_anomalies.md:203-216`.
- Keep T:590-593 ("Against default out of the box, ..."), adding ", jobs 9556681 and 9558919" after "1.0% at 128". 3.78% and 1.01% are the C/B means in `L/opt-3arm-m31-none-g16-9556681/summary.json:92` and `:359` and the same lines of -9558919. For DeepSeek-R1, C/B is 1.31% against C/A 1.55% at 4 per GPU (9558351 and 9558826), so "no such gap" holds.
- Delete T:581-589 and T:594-596, which describe the old chart: tok/s at 4 and 128 per GPU, the pair spread at 128, the earlier-build P1S rows and the EPLB-off provenance. Also delete T:597-601 to meet the three-bullet cap. The mechanism and the 24 MiB KV cache stay at T:184-186; the same-GPU-code and 342 MiB points go to the design doc.

The same claim on other slides (no chart; lands with this re-render):
- T:181-183, "Maximize throughput through a failure", EXTRA. Old: "On the final build with EPLB off, fault-tolerant throughput was 0.4 to 1.6% lower than default on the same all-to-all path, and up to 3.8% lower than MiniMax's out-of-the-box default." New: "On the final build, fault-tolerant throughput was 0 to 1.5% below default on the same all-to-all path in every EPLB mode, and up to 3.8% below MiniMax's out-of-the-box default at 4 requests per GPU."
- T:675, Summary, visible text. Old: "Healthy cost 1.3-1.6%". New: "Healthy cost 0-1.5%", which is 2 characters shorter.
- T:684, Summary, main path. Old: "healthy serving costs 1.3 to 1.6% at low load". New: "healthy serving costs 0 to 1.5%".
- T:692-693, Summary, EXTRA. Old: "The healthy cost is against default on the same all-to-all path at 4 requests per GPU; at 128 it is 0.4% on DeepSeek-R1 and 1.4% on MiniMax." New: "The healthy cost is against default on the same all-to-all path, at 32 and 128 requests per GPU in every EPLB mode."
- T:892-894, appendix lifecycle slide (figs.lifecycle), main path. Old: "In separate final-build measurements with EPLB off, healthy fault-tolerant throughput was 0.4 to 1.6% below default on the same all-to-all path." New: "In separate final-build measurements, healthy fault-tolerant throughput was 0 to 1.5% below default on the same all-to-all path."

## 2. Time-to-serve fold (main path and EXTRA; re-render figs.time_to_serve: yes)
- Data and code, per `time_to_serve_fold_proposal.md:10-13, 26-27`. The restarts come from `restart_9588650_restart.csv` and `restart_9588651_restart.csv`, and TICKS at `W/design/slides/figs/time_to_serve.py:15` becomes (0, 2, 4, 6), as in `L/paste/draft_time_to_serve.png`. Suggested: point `RESTART_PHASES` (`W/design/svg_charts.py:109`) at new file names instead of overwriting `hero_restart_phases.csv`, because the hero's restart is still job 9551528 (229.5 s). Only `time_to_serve.py:43` and the doc's `fig10` (`svg_charts.py:454`) read these files, so fig10 re-renders too and the hero's "3.8 minute" restart at T:67 and T:970 stays. The DESIGN_DOC edits in `time_to_serve_fold_proposal.md:32-42` land with this.
- Already stale before the fold: the deck's chart (`render/figures_nv/figs.time_to_serve.png`, 04:23) shows the final-build seconds bars, 1.9, 3.0, 1.5 and 1.8 s, while the notes still say "2.1 to 3.2".
- Restart numbers. DeepSeek-R1: 48.2 + 76.8 + 112.0 = 237.0 s = 3.95 min (`restart_9588650_restart.csv:2-5`). MiniMax: 47.9 + 47.8 + 140.7 = 236.4 s = 3.94 min (`restart_9588651_restart.csv:2-5`). Each is the median of three restarts with node-local caches, measured from kill to first answer: 280.6, 218.2 and 237.0 s (`L/opt2-restart-cache-9588650/r1/steps.jsonl:1-3`), and 397.0, 223.9 and 236.4 s (`L/opt2-restart-cache-9588651/m31/steps.jsonl:1-3`).
- The restarts ran with fault tolerance off: `03_local/server.rank0.log:4` loads `configs/r1-main.yaml` or `m31-main.yaml`, and `:975` (R1) and `:96896` (MiniMax) log `enable_wide_ep_fault_tolerance=False`. The caches are on node-local disk per `L/opt2-restart-cache-9588651/opt2_restart_cache_rank.sh:9-10, 19-21`.
- Replacement numbers: 264.5 s = 4.41 min (`W/design/data/replacement_startup_phases.csv:4`, job 9488337) and 229.0 s = 3.82 min (`:22`, job 9488340). These are the median-total rows that `replacement_parts()` picks (`svg_charts.py:121-132`).
- Seconds bars: `W/design/data/failover_phases_final.csv:2-3, 8-9`, read by `svg_charts.py:102-106`. `first_token_s` is 1.483, 1.763, 1.891 and 2.987 s, and `totals_s` spans 1.483 to 3.342 s.

Time-to-serve slide (slide 25, T:509):
- T:510-511, main path. Old: "How fast does serving come back? With EPLB off, the next streamed token comes a median 2.1 to 3.2 seconds after a rank crash or node-process loss." New: "How fast does serving come back? With EPLB off, the next streamed token comes a median 1.6 to 3.0 seconds after a rank crash or node-process loss." The bars become medians of three faults (`L/bench-audit/bd_pooled_n3_check.md:47-54`): R1 2.195 s crash, 2.987 s node; MiniMax 1.598 s and 1.775 s. LEAD DECIDE, R1 crash only: the scaling run 9591514's three DEP16 crashes use a config byte-identical to 9588753's (`r97_claims_review.md`), and pooling them gives n=6 with a median of 1.981 s. The n=3 bar follows the rule fixed before the data (matrix cells only). Either choice leaves the 1.6 to 3.0 s range unchanged. The current chart plots the lower of two faults (R1 crash 1.9 s). Each n=3 value was checked against the raw readout rows (`L/readout-9588753.csv`, `L/readout-9588754.csv`). Draft: `L/paste/draft_time_to_serve.png`, from `L/bench-audit/draft_time_to_serve_chart.py` (rendered 05:56:48 and inspected). `rebuild_final.py --render` must reproduce these four medians before the fold.
- T:515-517, main path. Old: "A full restart takes 3.8 or 11.1 minutes with fault tolerance off, on DeepSeek-R1 or MiniMax. A DeepSeek-R1 replacement takes about as long, costing capacity, not availability, since the survivors keep serving." New: "With fault tolerance off, a full restart takes about 4 minutes on either model. A replacement takes about as long, a bit longer on DeepSeek-R1, costing capacity, not availability, since the survivors keep serving." The chart shows 4.4 against 4.0 min on R1 and 3.8 against 3.9 min on MiniMax.
- T:524-525, EXTRA (APPLIED Dec 4 08:20, worker r101, with "development build" for the replacements). Old: the NVFP4 sentence on jobs 9488337 to 9488342 and the final build's 1.5 to 3.3 s on jobs 9551779 and 9551780. New: "The seconds bars are medians of three faults on the final build with EPLB off, jobs 9551779, 9551780, 9588753 and 9588754, 1.5 to 3.3 s over all faults. Restarts are medians of three with every cache on node-local disk, jobs 9588650 and 9588651, and replacements medians of three on a development build, jobs 9488337 and 9488340. " The probe sentences after it, from "In two separate probes" (T:525-529), stay.
- T:530-531, EXTRA: see switch 4. The NFS sentence no longer matches any bar.

The same claim on other slides (no chart; lands with this re-render):
- T:187, "Maximize throughput through a failure", EXTRA. Old: "A full restart of DeepSeek-R1 takes 3.8 minutes, all at zero throughput." New: "A full restart takes about 4 minutes on either model, all at zero throughput."
- T:365-366, the statement slide "Startup takes minutes and runs collectives with every rank." (T:354), EXTRA. Old: "a full restart of default TensorRT-LLM took 3.8 min on DeepSeek-R1." New: "a full restart with fault tolerance off took about 4 min on either model."
- T:673, Summary, visible text. Old: "Serving again in 2 to 3 s". New: "Serving again in 1.6 to 3.0 s", which is 4 characters longer, so check that it fits.
- T:680-681, Summary, main path. Old: "In numbers: serving resumes in a median 2 to 3 seconds instead of a 4 to 11 minute restart, and no request failed across 38 faults." New: "In numbers, serving resumes in a median 1.6 to 3.0 seconds instead of a 4 minute restart, and no request failed across 47 faults." The 47 faults are all on the final build, with 0 of 1,325,568 requests failed:
  - the 12 pooled cells, 36 faults, 0 of 979,968 (`bd_pooled_n3_check.md:80`);
  - the rank-8 probe 9588756, 2 faults, 0 of 86,016 (`:32-35`);
  - the scaling run 9591514, 9 faults, 0 of 259,584 (`scale_summary.json` failed=0 at L16 to L492).
  The count leaves out the restarts 9588650 and 9588651, which run with fault tolerance off and are not failovers. It also leaves out the k2/k3 faults of 9551781 and 9551782 and the 2048-request appendix jobs, which this check didn't read out. Add them only after their readouts are done.
- T:690, Summary, EXTRA. Old: "Time to serve is the median with EPLB off over crashes and node-process losses on both models." New: "Time to serve is the median of three faults on the final build with EPLB off, over crashes and node-process losses on both models."
- Superseded: `L/bench-audit/failover_phases_final.csv` (04:33) made each seconds bar the mean of two faults (R1 crash 2.6 s). The n=3 medians above replace it.

## 3. DEP8/16/32 scaling (EXTRA only; re-render: no; APPLIED to talk.py 06:17, deck rebuilt)
Judge 06:49 rated the 06:17 hunk WORSE because the bullet didn't name its job, so the next bullet's six jobs read
as its source (`L/judge/talk-1204-0647.md`). Applied at 06:54: "Job 9591514 crashed DeepSeek-R1 three times each at
8, 16 and 32 GPUs, and no request failed. Kill to commit averaged 2.16, 1.61 and 1.33 s, since a lost rank holds
fewer experts." The next bullet now opens "The chart's phases come from ...". Deck rebuilt 06:54, re-judged next.
Appendix slide "Where failover time goes" (T:859). Its EXTRA already has three bullets, so the new bullet replaces T:879-880, which describes the earlier chart (see "Found while checking").
- T:879-880 old: "MiniMax's 1.15 s of backing with EPLB off is one slow survivor. The median over its survivors is 0.55 s." New (29 words): "At 8, 16 and 32 GPUs, three crashes each, DeepSeek-R1's kill to commit averaged 2.16, 1.61 and 1.33 s, since a lost rank holds fewer experts. No request failed." The kill-to-commit values come from `tools/readout_failover.py` (`L/bench-audit/readout-9591514-dep{8,16,32}.csv`), the same definition as every other failover number. The driver's own `kill_to_commit_s` in `scale_summary.json` (2.75, 2.03 and 1.55 s) runs 0.2-0.6 s high and contradicts its own first token (for example DEP16 fault 0: commit 2.188 s, first token 2.011 s). A lost rank holds 256 / 8, 16 or 32 = 32, 16 or 8 experts. The degraded throughput (81.4, 90.1 and 92.1% of healthy) stays out: the 8-GPU run used a larger KV cache fraction, so that trend isn't clean. It is on the backup chart `L/paste/draft_scale.png` (`L/bench-audit/draft_scale_chart.py`) with that caveat, and the job id goes to SOURCES.md, not the figure. On that chart each survivor's restore totals 2024, 1429 and 1108 ms; the untimed part, mostly the CPU restore plan (inferred), is 662, 154 and 80 ms of it. Method, per survivor: the logged total minus KV cache shrink, remap, back, load, install and rearm; then the median over survivors for each fault and the mean over the three faults. Reviewer 7fbd6bac reproduced these numbers (`r97_claims_review.md`, claim 4).
- Sources in `L/opt2-scale-9591514/scale_summary.json`:
  - Kill to commit: L21, L80 and L139 (8 GPUs), L200, L259 and L318 (16), L379, L438 and L497 (32).
  - Degraded: L56, L115 and L174; L235, L294 and L353; L473 and L532. The 32-GPU crash0 value is 88356.4 / 95917.7 = 92.1% (L413, L418). Never use the logged 98.4% (L414), which is a baseline artifact (`scale_summary_check.md:42-48`).
  - Failed: 0 at L16, L75, L134, L195, L254, L313, L374, L433 and L492.
  - Mechanism: `scale_summary_check.md:68, 122-125, 239-241`. KV cache fraction 0.6 against 0.5: `W/tools/opt2_scale_lib.sh:44-45`, which was only read.

## 4. First-replacement JIT warmup (EXTRA only; re-render: no)
This goes on the time-to-serve slide, at the start of its second EXTRA bullet (T:530-531). The Rejoin slide's EXTRA (T:411-420) already has four bullets.
- Old: "MiniMax's restart spends minutes on a kernel cache's file lock over NFS while sizing the KV cache, a pass its replacement skips by reusing the recorded size. " New: "On the final build with offline EPLB, the first MiniMax replacement in a deployment spent 212 to 215 s compiling JIT kernels, jobs 9551782 and 9588755. Each process takes the first free slot of a shared JIT kernel cache, so a replacement on a cold slot compiles again: about 3.5 minutes on MiniMax and 1.5 on DeepSeek-R1. One on a warm slot spent under 7 s, and giving a replacement the failed rank's slot would always warm it. " The rest of the bullet (job 9562188, T:531-537) stays. The NFS story remains on the appendix slide "Two optimizations" (T:934).
- Sources:
  - First replacement, 212.1 s (pid 707606): 57.5 + 98.7 + 55.9 s at `L/opt2-matrix-9551782/m31_offline/server.node1.log:389387, 389593, 389610`.
  - Later replacement, 6.6 s (pid 765797): 0.2 + 4.1 + 2.3 s at `:537330, 537740, 537769`.
  - Job 9588755, 214.7 s (pid 2013440): 58.1 + 99.8 + 56.8 s at `L/opt2-matrix-9588755/m31_offline/server.node1.log:389354, 389560, 389577` (job COMPLETED 05:34, 0:0).
  - Builds and cases: `L/opt2-matrix-9551782.out:1-2` and `L/opt2-matrix-9588755.out:1-2` (79dc3673bb, m31_offline cases). The slot rule, verified Dec 4 05:15: `tensorrt_llm/llmapi/mpi_session.py:96-112` at 79dc3673bb takes the first `rank-<slot>` whose `.lock` it can flock, and the slots persist. Slots taken: bd-C's first M3.1 replacement got rank-52, a cold slot, against rank-84 to 87 at the initial start (`L/opt2-matrix-9588755/m31_offline/server.node1.log:70-76`). R1 replacements that got rank-24 to 27 back spent 72 s in final executor creation; those on rank-41, 42, 43 or 56 spent 161-166 s (`first_replacement_jit.md`). The matching doc line is `doc-proposals.md` #25; the lever is a whiteboard Q&A answer, not a slide claim.

## 5. Rejoin pause (main path; re-render fig_rejoin_pause_final: yes)
- APPLIED Dec 4 07:09 by worker r99, with different numbers from the ones below. `fig_rejoin_pause_final()` calls
  `appendix_data()`, which at 07:05:11 rewrote `W/design/data/appendix_rejoin_final.csv` (and
  `appendix_degraded_final.csv`, whose figure was not re-rendered) from every readout, adding 9588753 to 9588756. The
  chart's medians, recomputed from that CSV, give 0.37 to 0.72 s offline on both models and online 0.94 to 1.43 s
  (R1) and 0.64 to 1.03 s (MiniMax). The longest single rejoin is 1.467 s, 70 rejoins, 0 failed requests. T:893-895
  carry those, and the job list at T:415-417 gains 9560035 and 9588753 to 9588756. The Rejoin slide's per-mode
  medians still hold: 0.61 and 0.63 s offline, 0.92 and 1.30 s online.
Appendix slide "Rejoin pause" (T:903). T:906 old: "0.68 to 1.08 on MiniMax." New: "0.64 to 1.02 on MiniMax." This was decided in `L/pptx-changes.md:8-20`. Checked: the MiniMax online medians are 0.64 s (`W/design/data/appendix_rejoin_final.csv:23-26`, n = 4) to 1.02 s (`:31-34`, n = 4). Without job 9560035 they are the old 0.68 and 1.08 s. The offline range (0.39 to 0.68 s), the DeepSeek-R1 online range (0.94 to 1.44 s) and the 1.47 s maximum (`:64`) don't change.

## Found while checking (not one of the five)
- "Where failover time goes", T:879-880: on the final-build chart that fig11 draws, no MiniMax EPLB-off survivor backs more than 0.68 s (`L/bench-audit/survivor_phases_final.csv:79`; the bar is 0.60 s, `failover_phases_final.csv:2`), so "1.15 s" describes an earlier chart. Switch 3 replaces this bullet.
- Same slide, T:881-882 (APPLIED 06:17 with switch 3). Old: "on an earlier build, jobs 9488337 to 9488342". New: "on the final build, jobs 9551779 to 9551782, 9555541 and 9560035". fig11 reads `failover_phases_final.csv` (`svg_charts.py:135-144, 532`), and its `job_id` column lists these jobs (rows 2-13). The 0.5 to 1.3 s coordination range is right (`coordination_s` 0.494 to 1.308).
- Not audited here: the main-path numbers on that slide, such as "median failure" and "up to about a second" of backing.
