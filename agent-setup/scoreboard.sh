#!/bin/bash
# The numbers every reflection starts from (worker at each turn end, lead at each check).
REPO="/lustre/fs1/portfolios/coreai/projects/coreai_comparch_trtllm/users/arusli/src/TensorRT-LLM"
C="$REPO/.wideep-ft-runs/claude"
L="$C/logs"
TAG=archive/talk-doc-2026-12-02
cd "$REPO"
echo "== scoreboard $(date '+%H:%M PT')"
for q in short interactive normal free; do
  echo "  GPU $q: $(squeue -u arusli -h -q $q -t R | wc -l) running, $(squeue -u arusli -h -q $q -t PD | wc -l) pending"
done
echo "  gpu-ready scripts: $(ls "$L"/gpu-ready/*.sh 2>/dev/null | wc -l); node-hours since 18:00: $(sacct -u arusli -S 2026-12-02T18:00 -X -n -P -o elapsedraw,nnodes | awk -F'|' '{s+=$1*$2} END {printf "%.0f", s/3600}')"
D=$(mktemp -d)
for f in design/slides/talk.py design/DESIGN_DOC.md; do
  git show "$TAG:.wideep-ft-runs/claude/$f" > "$D/a"
  echo "  $f: $(diff "$D/a" "$C/$f" | grep -c '^[<>]') lines changed vs tag"
done
echo "  doc proposal pending promotion: $(diff "$C/design/DESIGN_DOC.md" "$C/design/DESIGN_DOC.proposed.md" | grep -c '^[<>]') lines"
echo "  judge: $(grep -c 'accepted' "$L/judge.log" 2>/dev/null) accepted, $(grep -c 'WORSE hunks' "$L/judge.log" 2>/dev/null) WORSE; last: $(grep 'JUDGE:' "$L/judge.log" 2>/dev/null | tail -1)"
for a in "$L"/claims-audit-*.md; do
  echo "  $(basename "$a"): $(grep -c -E '^(## )?[0-9]+\. ' "$a") rows, $(grep -c -E '^STATUS: ' "$a") with a STATUS line"
done
echo "  PR review rounds: $(ls "$L"/review-round*.md 2>/dev/null | xargs -r -n1 basename | tr '\n' ' ')"
echo "  USER_VALUES phrasing hits (values_check.sh): $(bash "$L/values_check.sh" "$L/MORNING_DRAFT.md" "$L/bench-audit/notes_fold_proposal.md" "$C/design/DESIGN_DOC.proposed.md" "$C/design/slides/talk.py" 2>/dev/null | wc -l)"
# Every quoted failover time comes from tools/readout_failover.py, never a driver's own summary. 9556811 has no
# readable rows (Slurm killed attempt 1; bd_pooled_n3_check.md:36-37).
no_readout=$(for d in "$L"/opt2-matrix-[0-9]* "$L"/opt2-scale-[0-9]*; do
  j=${d##*-}; [ "$j" = 9556811 ] && continue
  ls "$d"/*/summary.json "$d"/scale_summary.json 2>/dev/null | grep -q . || continue
  grep -q -m 1 -E '(commit|AFTER_SHA)=79dc3673bb' "$L/${d##*/}.out" 2>/dev/null || continue
  grep -q -m 2 'SMOKE=1' "$L/${d##*/}.out" && continue
  ls "$L/readout-$j.csv" "$L/bench-audit/readout-$j"-*.csv 2>/dev/null | grep -q . || echo "$j"; done)
echo "  finished final-build failover jobs with no readout CSV: $(echo $no_readout | wc -w) $(echo $no_readout)"
# appendix_data() rewrites both CSVs whenever either figure renders, so a figure older than its CSV no longer
# matches its data, and its notes need re-checking when it is re-rendered.
stale_figs=$(for p in appendix_degraded_final:fig_degraded_final appendix_rejoin_final:fig_rejoin_pause_final; do
  [ "$C/design/data/${p%%:*}.csv" -nt "$C/design/figures/${p##*:}.svg" ] && echo "${p##*:}"; done)
echo "  appendix figures older than their design/data CSV: $(echo $stale_figs | wc -w) $(echo $stale_figs)"
echo "  open GUARD/AUDIT lines (last 2 h): $(grep -c -E "$(date '+%b %d') ($(date -d '-1 hour' +%H)|$(date +%H)):.. PT (GUARD|AUDIT)" "$L/LEAD_TO_WORKER.md")"
# Every stamp the worker writes comes from `date`; one later than now misdates the record.
ahead=$(grep -h -o -E "(Dec $(date +%-d)|$(date +%F)) [0-9]{2}:[0-9]{2} PT" "$L/MORNING_DRAFT.md" "$C/STATUS.md" \
  "$L/WORKER_LOG.md" "$L/pptx-changes.md" "$L/doc-proposals.md" "$L/LEAD_NEEDS_USER.txt" "$L/gpu-queue.md" \
  "$L/retro.md" "$L"/bench-audit/*.md 2>/dev/null | awk -v now="$(date +%H:%M)" '$(NF-1) > now {n++} END {print n + 0}')
echo "  timestamps later than now: $ahead"
