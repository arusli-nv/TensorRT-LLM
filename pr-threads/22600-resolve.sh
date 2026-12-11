#!/usr/bin/env bash
# Resolve the 16 automated-review threads on #22600 that already carry a verified reply
# (22600-answered-unresolved.json) and append each result to 22600-resolved.txt.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
export GH_CONFIG_DIR=${GH_CONFIG_DIR:-$HOME/.config/gh}
python3 -c 'import json, sys; [print(t["id"]) for t in json.load(open(sys.argv[1]))]' \
    "$HERE/22600-answered-unresolved.json" |
    while read -r id; do
        gh api graphql \
            -f query='mutation($id: ID!) { resolveReviewThread(input: {threadId: $id}) { thread { id isResolved } } }' \
            -f id="$id" --jq '.data.resolveReviewThread.thread | "\(.id) resolved=\(.isResolved)"' |
            tee -a "$HERE/22600-resolved.txt"
    done
