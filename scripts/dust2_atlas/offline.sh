#!/usr/bin/env bash
set -eu
source scripts/dust2_atlas/env.sh
for site in "$@";do
    export MOTION_ROOT=$B/$site
    if [[ ! -s "$MOTION_ROOT/fused/matches.npz" ]]; then "$G" -u "$T/fusion.py" pairs >"$MOTION_ROOT/x.log" 2>&1; fi
    if [[ ! -s "$MOTION_ROOT/xbank/sparse.npz" ]];then "$C" -u "$T/fusion.py" build >>"$MOTION_ROOT/x.log" 2>&1; fi
    "$C" "$T/prune.py"
done
