#!/bin/bash
# PR worker v2 supervisor: runs until logs/STOP_PR exists or dynamic logs/PR_WORKER_DEADLINE passes.
# Rotates to a fresh chat every 10 turns to prevent context rot, and passes an explicit prompt
# aligned with .cursor/permissions.json so Auto-review allows authorized Slurm/GitHub actions.
# Usage: tmux new -d -s prworker2 "bash .wideep-ft-runs/claude/logs/run_pr_worker_v2.sh [handoff_agent_pid handoff_loop_pid]"
set -u
REPO="/lustre/fs1/portfolios/coreai/projects/coreai_comparch_trtllm/users/arusli/src/TensorRT-LLM"
LOGS="$REPO/.wideep-ft-runs/claude/logs"
OUT="$LOGS/pr_worker_tmux.log"
DEADLINE_FILE="$LOGS/PR_WORKER_DEADLINE"
AGENT=/home/arusli/.local/bin/cursor-agent
MODEL=${PR_WORKER_MODEL:-claude-opus-5-5-high}
ROTATE_EVERY=${PR_WORKER_ROTATE_EVERY:-10}
CHAT_FILE="$LOGS/.guard/pr_worker_v2_chat_id"

cd "$REPO"
mkdir -p "$LOGS/.guard"
touch "$LOGS/PR_WORKER_LOG.md" "$LOGS/CHECKLIST.md"

# Optional clean handoff from a running v1 supervisor without disturbing its active turn.
HANDOFF_AGENT_PID="${1:-}"
HANDOFF_LOOP_PID="${2:-}"
if [ -n "$HANDOFF_AGENT_PID" ]; then
  echo "=== pr worker v2 waiting for active v1 agent pid $HANDOFF_AGENT_PID ($(date)) ===" >> "$OUT"
  while kill -0 "$HANDOFF_AGENT_PID" 2>/dev/null; do
    sleep 5
  done
  if [ -n "$HANDOFF_LOOP_PID" ] && kill -0 "$HANDOFF_LOOP_PID" 2>/dev/null; then
    echo "=== pr worker v2 stopping idle v1 supervisor pid $HANDOFF_LOOP_PID ($(date)) ===" >> "$OUT"
    kill "$HANDOFF_LOOP_PID" 2>/dev/null || true
    sleep 2
  fi
  echo "=== pr worker v2 handoff complete ($(date)) ===" >> "$OUT"
fi

read_deadline() {
  local raw="2026-12-11 22:00"
  if [ -s "$DEADLINE_FILE" ]; then
    raw=$(head -n 1 "$DEADLINE_FILE")
  fi
  date -d "$raw" +%s
}

PROMPT_FRESH="Read $LOGS/PR_WORKER_BRIEF.md in full (your charter), then the top of $LOGS/LEAD_TO_PR_WORKER.md, \
then $LOGS/CHECKLIST.md and squeue -u arusli. Follow the two-lane priority model (Lane 1 PR cleanliness & open \
bugs first; Lane 2 core optimizations in isolated ../pr-worktrees/L2-* worktrees and continuous red-team/log-mining \
discovery via parallel Sonnet/Opus subagents). You are explicitly authorized within .cursor/permissions.json to: \
submit, monitor, and cancel arusli's own Slurm GPU jobs (sbatch/scancel with explicit job IDs), push to the fork \
remote, post '/bot run' and verified replies to '_Automated review finding, not manually verified._' threads on \
arusli-nv's PRs, and open GPU-proven Lane 2 draft PRs targeting feat/wide-ep-ft-mvp. Never push to approved frozen \
PRs (A-D, E, G, main PRs), never reply to human reviewers, never run rm, and never edit a worktree with an active \
Slurm job. Advance the highest-value work to a checkpoint within 60 minutes, update $LOGS/CHECKLIST.md, append a \
turn entry with REFLECT to $LOGS/PR_WORKER_LOG.md, and end your turn."

PROMPT_CONT="Continue. Read the top of $LOGS/LEAD_TO_PR_WORKER.md, $LOGS/CHECKLIST.md, and squeue -u arusli \
(charter: $LOGS/PR_WORKER_BRIEF.md). Advance Lane 1's highest unblocked item while keeping GPU slots and parallel \
Lane 2 / discovery subagents productive within worktree and invariant guardrails. You are explicitly authorized \
within .cursor/permissions.json to submit/cancel arusli's Slurm jobs (sbatch/scancel), push to fork, post \
'/bot run' and verified automated-review replies on arusli-nv's PRs, and open GPU-proven Lane 2 draft PRs \
targeting feat/wide-ep-ft-mvp. Never push to approved frozen PRs, never reply to humans, never run rm. Update \
$LOGS/CHECKLIST.md, append a turn entry with REFLECT to $LOGS/PR_WORKER_LOG.md within 60 minutes, and end your turn."

n=0
idle=0
CHAT=""
while [ ! -e "$LOGS/STOP_PR" ] && [ "$(date +%s)" -lt "$(read_deadline)" ]; do
  n=$((n + 1))
  if [ -z "$CHAT" ] || [ $(( (n - 1) % ROTATE_EVERY )) -eq 0 ]; then
    CHAT=$("$AGENT" create-chat)
    echo "$CHAT" > "$CHAT_FILE"
    prompt="$PROMPT_FRESH"
    echo "=== pr worker v2 turn $n fresh chat $CHAT ($(date)) ===" >> "$OUT"
  else
    prompt="$PROMPT_CONT"
    echo "=== pr worker v2 turn $n start ($(date)) ===" >> "$OUT"
  fi

  before_log=$(sha256sum "$LOGS/PR_WORKER_LOG.md" "$LOGS/CHECKLIST.md" | sha256sum | cut -c1-16)
  timeout 75m "$AGENT" -p --resume "$CHAT" --model "$MODEL" --auto-review --sandbox disabled --trust \
    --workspace "$REPO" "$prompt" >> "$OUT" 2>&1
  rc=$?
  echo "=== pr worker v2 turn $n end $(date) (exit $rc) ===" >> "$OUT"

  after_log=$(sha256sum "$LOGS/PR_WORKER_LOG.md" "$LOGS/CHECKLIST.md" | sha256sum | cut -c1-16)
  if [ "$after_log" = "$before_log" ]; then
    idle=$((idle + 1))
    echo "=== v2 turn $n wrote no log/checklist update (idle $idle) ===" >> "$OUT"
    if [ "$idle" -ge 3 ]; then
      echo "=== idle three turns in a row: stopping ===" >> "$OUT"
      break
    fi
  else
    idle=0
  fi
  sleep 10
done
echo "=== pr worker v2 supervisor finished $(date) after $n turns ===" >> "$OUT"
