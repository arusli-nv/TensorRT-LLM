#!/bin/bash
# Posts the verified #22675 automated-review replies in 22675-replies.json (the remap thread waits for the B
# decision) and appends each reply URL to 22675-posted.txt. A comment id already in the log is skipped.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
LOG=$HERE/22675-posted.txt
WORK=$(mktemp -d)
python3 - "$HERE/22675-replies.json" "$WORK" <<'EOF' || exit 1
import json, sys
for e in json.load(open(sys.argv[1])):
    open(f"{sys.argv[2]}/{e['comment']}", "w").write(e["body"])
    print(e["entry"].replace(" ", "_"), e["comment"], file=open(f"{sys.argv[2]}/list", "a"))
EOF
echo "# #22675 replies posted $(date '+%b %d %H:%M PT'): entry, review comment id, reply URL" >> "$LOG"
ok=0; fail=0
while read -r entry id; do
    if grep -q " $id https://" "$LOG"; then continue; fi
    url=$(GH_CONFIG_DIR=~/.config/gh gh api -X POST "repos/NVIDIA/TensorRT-LLM/pulls/22675/comments/$id/replies" \
        -F "body=@$WORK/$id" -q .html_url 2> "$WORK/err")
    if [ -n "$url" ]; then ok=$((ok + 1)); echo "$entry $id $url" >> "$LOG"
    else fail=$((fail + 1)); echo "$entry $id FAILED $(head -c 200 "$WORK/err")" >> "$LOG"; fi
    sleep 1
done < "$WORK/list"
echo "posted $ok, failed $fail" | tee -a "$LOG"
