#!/bin/bash
# Independent judge (another model family) of the talk notes and the design doc. It rates every changed hunk of
# talk.py and DESIGN_DOC.proposed.md against the last accepted version. PASS (no WORSE hunk) accepts the
# snapshot; for the doc that promotes it to DESIGN_DOC.md. WORSE hunks become a GUARD line for the worker.
REPO="/lustre/fs1/portfolios/coreai/projects/coreai_comparch_trtllm/users/arusli/src/TensorRT-LLM"
C="$REPO/.wideep-ft-runs/claude"
L="$C/logs"
G="$L/.guard"
exec 9>"$G/judge.lock"
flock -n 9 || exit 0
mkdir -p "$L/judge"
D=$(mktemp -d)
cd "$REPO"
for k in talk doc; do
  if [ "$k" = talk ]; then cur="$C/design/slides/talk.py"; acc="$G/talk.accepted.py"
  else cur="$C/design/DESIGN_DOC.proposed.md"; acc="$G/DESIGN_DOC.md"; fi
  cp "$cur" "$D/$k.new"
  cmp -s "$D/$k.new" "$acc" && continue
  diff -u "$acc" "$D/$k.new" > "$D/$k.diff"
  rep="$L/judge/$k-$(date +%m%d-%H%M).md"
  echo "=== judge $k start $(date) ===" >> "$L/judge.log"
  timeout 45m /home/arusli/.local/bin/cursor-agent -p --model gpt-5.6-sol-xhigh --auto-review --sandbox disabled \
    --trust --workspace "$REPO" "You are an independent judge of edits to a 30-minute conference talk's speaker notes \
(talk.py) or its design doc (DESIGN_DOC). The user's top rule: never degrade; an edit stays only if it is clearly \
better. Edit no file except $rep; never run rm. Read the unified diff $D/$k.diff (old = last accepted version, \
new = the worker's current version) and only the hunks' context. Style authorities: .claude/skills/speaker-notes/SKILL.md \
(notes) and .claude/skills/writing/SKILL.md (prose); read each once, capped at 300 lines. Check every number or \
factual claim a hunk adds or changes against its source: code at git ref 79dc3673bb (git show 79dc3673bb:<path>), \
.wideep-ft-runs/claude/design/data/ (SOURCES.md maps numbers to jobs), or a job log it names; at most 25 lookups. \
Slides 12-14 (Coordination without a communicator, Finding a hung rank, Failover) are approved by the user and \
must not change. The worker answers past verdicts in logs/pptx-changes.md (talk) and logs/doc-proposals.md \
(doc), and the lead's verified sources are in .wideep-ft-runs/claude/design/data/SOURCES.md: a hunk the worker \
defended with evidence you can verify is not WORSE; a disputed hunk whose evidence you cannot verify stays WORSE. \
Read your previous verdict for this file (newest $k-*.md in $L/judge/) and stay consistent with it unless the \
text or evidence changed. Rate each hunk BETTER, SAME or WORSE with one line why. WORSE means any of: a new error, \
overclaim or unsourced number; less clear when spoken or read; more words without more insight; lost approved \
or correct content; history or process talk; unfair to vLLM or SGLang. For each WORSE hunk give the exact \
fix (restore the old text or a better rewrite). Write the ratings to $rep and make its last line exactly \
'VERDICT: PASS' if no hunk is WORSE, else 'VERDICT: WORSE'." >> "$L/judge.log" 2>&1
  stamp=$(date '+%b %d %H:%M PT')
  if tail -3 "$rep" 2>/dev/null | grep -q "VERDICT: PASS"; then
    if [ "$k" = doc ]; then python3 "$L/worker_guard.py" accept-doc "$D/$k.new"; else cp "$D/$k.new" "$acc"; fi
    echo "- $stamp JUDGE: $k accepted ($rep)" >> "$L/judge.log"
  elif [ -s "$rep" ]; then
    echo "- $stamp JUDGE: $k has WORSE hunks ($rep)" >> "$L/judge.log"
    python3 "$L/worker_guard.py" note "JUDGE: $k has WORSE hunks: fix or restore each as $rep says, before other text work."
  else
    echo "- $stamp JUDGE: $k judge produced no report" >> "$L/judge.log"
  fi
done
