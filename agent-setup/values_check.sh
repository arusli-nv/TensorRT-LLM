#!/bin/bash
# Flags the phrasing USER_VALUES.md:43-44 rules out (thresholds, multiplier callouts, history notes) in the files
# given. Quoted old text matches too: read each hit. Usage: bash logs/values_check.sh FILE...; exits 1 on any hit.
grep -n -i -E 'within [0-9.]+ ?%|under [0-9.]+ ?%|budget|non-inferior|[0-9]{2,}x\b|earlier (version|build)|recompiled? JIT|above 100 ?%' "$@" && exit 1
exit 0
