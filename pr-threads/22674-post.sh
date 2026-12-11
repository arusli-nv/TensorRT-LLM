#!/bin/bash
# Posts the 54 verified #22674 automated-review replies in 22674-replies.json (the two remap threads,
# b1 entries 5 and 6, wait for the B decision) and appends each reply URL to 22674-posted.txt.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
LOG=$HERE/22674-posted.txt
WORK=$(mktemp -d)
python3 - "$HERE/22674-replies.json" "$WORK" <<'EOF' || exit 1
import json, sys
for e in json.load(open(sys.argv[1])):
    open(f"{sys.argv[2]}/{e['comment']}", "w").write(e["body"])
    print(e["entry"], e["comment"], file=open(f"{sys.argv[2]}/list", "a"))
EOF
echo "# #22674 replies posted $(date '+%b %d %H:%M PT'): entry, review comment id, reply URL" >> "$LOG"
ok=0; fail=0
while read -r entry id; do
    if grep -q " $id https://" "$LOG"; then continue; fi
    url=$(GH_CONFIG_DIR=~/.config/gh gh api -X POST "repos/NVIDIA/TensorRT-LLM/pulls/22674/comments/$id/replies" \
        -F "body=@$WORK/$id" -q .html_url 2> "$WORK/err")
    if [ -n "$url" ]; then ok=$((ok + 1)); echo "$entry $id $url" >> "$LOG"
    else fail=$((fail + 1)); echo "$entry $id FAILED $(head -c 200 "$WORK/err")" >> "$LOG"; fi
    sleep 1
done < "$WORK/list"
echo "posted $ok, failed $fail" | tee -a "$LOG"
