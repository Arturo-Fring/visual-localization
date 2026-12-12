#!/usr/bin/env bash
set -eu
source scripts/dust2_atlas/env.sh
for site in "$@"; do
    export MOTION_ROOT=$B/$site
    for tag in loops fused; do
        "$C" "$T/repeat.py" "$tag" 117 >"$MOTION_ROOT/${tag}_117.log" 2>&1
    done
    "$G" "$T/query.py" loops_117 clean_117
    "$C" "$T/score.py" map loops_117 clean_117
done
