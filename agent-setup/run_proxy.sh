#!/bin/bash
# User proxy: every 10 minutes a Gemini model that has studied the user's own messages (USER_VALUES.md and the
# latest prompts) reads the current state and pushes the worker and the lead the way the user would.
# It writes only logs/proxy.md, logs/proxy-to-lead.md and up to three PROXY lines in LEAD_TO_WORKER.md.
REPO="/lustre/fs1/portfolios/coreai/projects/coreai_comparch_trtllm/users/arusli/src/TensorRT-LLM"
L="$REPO/.wideep-ft-runs/claude/logs"
OUT="$L/proxy_tmux.log"
cd "$REPO"
while [ ! -e "$L/STOP" ]; do
  python3 "$L/extract_prompts.py"
  S=$(mktemp)
  { bash "$L/scoreboard.sh"; echo; echo "== lead_check"; bash "$L/lead_check.sh" 2>&1 | head -40; } > "$S" 2>&1
  echo "=== proxy start $(date) ===" >> "$OUT"
  timeout 15m /home/arusli/.local/bin/cursor-agent -p --model gemini-4-neon-high --auto-review --sandbox disabled \
    --trust --workspace "$REPO" "You are the user's proxy (arusli, the owner of the Wide-EP fault-tolerance work in \
TensorRT-LLM), supervising an autonomous worker (tmux) and a lead agent overnight. You know the user from \
$L/USER_VALUES.md (read it fully) and the last 60 entries of $L/user-prompts.txt (tail -c 30000). Current state: \
$S (scoreboard and lead check), the top 40 lines of $L/LEAD_TO_WORKER.md, the top 40 lines of $L/WORKER_LOG.md, \
the tail of $L/lead-reflect.md and of $L/proxy.md (your past pushes: do not repeat one that was acted on), and the \
newest file in $L/judge/. Read at most 12 further files, only to check a specific suspicion. Then judge as the user \
would: is the work degrading anything, idle, lax, off the goals, missing an obvious high-value item, not proactive \
enough, wasting GPU or tokens, or stuck on process instead of real work on slides, figures, benchmarks, appendix, \
PRs? Never contradict the hard rules or the user's explicit decisions in USER_VALUES.md. Output: (1) append to \
$L/proxy.md a dated entry of at most 8 lines (what you saw, with numbers, and your pushes); (2) insert at most three \
lines right after the first heading line of $L/LEAD_TO_WORKER.md, each starting '- <Mon DD HH:MM> PT PROXY:' and \
naming a concrete action with its evidence (no line if nothing needs pushing); (3) overwrite \
$L/proxy-to-lead.md with your push to the lead agent (its own supervision: what it missed, what to verify or \
change), at most 6 lines, or the single word NONE. Be direct and concise like the user; no praise." >> "$OUT" 2>&1
  echo "=== proxy end $(date) (exit $?) ===" >> "$OUT"
  sleep 600
done
