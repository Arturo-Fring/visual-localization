#!/usr/bin/env bash
set -euo pipefail
source scripts/transfer/env.sh
site=$1
export MOTION_ROOT="$D/atlas/$site"
"$P" "$Q/render.py" "$site"
if [[ ! -s "$MOTION_ROOT/loops/matches.npz" ]];then
    MOTION_LEGACY_EMPTY=1 "$G" "$S/pairs.py" loops 2 18
fi
if [[ ! -s "$MOTION_ROOT/loops/sparse.npz" ]];then
    /usr/bin/time -v "$C" "$S/map_sfm.py" loops >"$MOTION_ROOT/mapper.log" 2>&1
    "$C" "$S/export.py" loops
fi
