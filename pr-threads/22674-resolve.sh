#!/usr/bin/env bash
# Resolve the automated-review threads on #22674 that carry the verified reply posted at 09:01
# (entries in 22674-posted.txt, thread ids in 22674-replies.json); the two remap threads got no reply and stay
# open for the user. A thread is resolved only if it is unresolved, its first comment carries the
# automated-review marker, and its last comment is still that reply. Results are appended to 22674-resolved.txt.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
export GH_CONFIG_DIR=${GH_CONFIG_DIR:-$HOME/.config/gh}
threads=$(mktemp)
gh api graphql --paginate -f query='
query($endCursor: String) {
  repository(owner: "NVIDIA", name: "TensorRT-LLM") {
    pullRequest(number: 22674) {
      reviewThreads(first: 100, after: $endCursor) {
        pageInfo { hasNextPage endCursor }
        nodes {
          id
          isResolved
          first: comments(first: 1) { nodes { body } }
          last: comments(last: 1) { nodes { author { login } } }
        }
      }
    }
  }
}' --jq '.data.repository.pullRequest.reviewThreads.nodes[] | tojson' > "$threads"
echo "live threads: $(wc -l < "$threads"), unresolved: $(grep -c '"isResolved":false' "$threads")"
python3 - "$HERE/22674-posted.txt" "$HERE/22674-replies.json" "$threads" <<'EOF' | while read -r id; do
import json
import sys

posted = {line.split()[0] for line in open(sys.argv[1]) if line.startswith("b")}
thread_of = {reply["entry"]: reply["thread"] for reply in json.load(open(sys.argv[2]))}
live = {t["id"]: t for t in map(json.loads, open(sys.argv[3]))}
markers = ("runtime-code-review-harness", "_Automated review finding, not manually verified._")
for entry in sorted(posted):
    tid = thread_of[entry]
    t = live.get(tid)
    if t is None:
        print(f"skip {entry} {tid}: not found", file=sys.stderr)
    elif t["isResolved"]:
        print(f"skip {entry} {tid}: already resolved", file=sys.stderr)
    elif not any(m in t["first"]["nodes"][0]["body"] for m in markers):
        print(f"skip {entry} {tid}: no automated-review marker", file=sys.stderr)
    elif t["last"]["nodes"][0]["author"]["login"] != "arusli-nv":
        print(f"skip {entry} {tid}: last comment by {t['last']['nodes'][0]['author']['login']}", file=sys.stderr)
    else:
        print(tid)
EOF
    if [ "${DRY_RUN:-0}" = 1 ]; then echo "would resolve $id"; continue; fi
    gh api graphql \
        -f query='mutation($id: ID!) { resolveReviewThread(input: {threadId: $id}) { thread { id isResolved } } }' \
        -f id="$id" --jq '.data.resolveReviewThread.thread | "\(.id) resolved=\(.isResolved)"' |
        tee -a "$HERE/22674-resolved.txt"
done
[ "${DRY_RUN:-0}" = 1 ] || echo "resolved in total: $(grep -c 'resolved=true' "$HERE/22674-resolved.txt")"
