#!/usr/bin/env bash
set -eu
source scripts/dust2_atlas/env.sh
for site in "$@"; do
    export MOTION_ROOT=$B/$site
    "$V" "$T/closures.py"
    "$C" "$T/vslam.py" --loops > "$MOTION_ROOT/sl4loops.log" 2>&1
    "$C" "$T/score.py" map sl4loops
done
