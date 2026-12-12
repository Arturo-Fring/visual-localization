#!/usr/bin/env bash
set -eu
source scripts/dust2_topology/env.sh
for s in "$@"; do
    export MOTION_ROOT=$B/$s
    "$C" "$L/geometry_eval.py" > "$H/$s/space.log"
    "$C" "$L/localize.py"
    "$C" "$L/accuracy.py" > "$H/$s/accuracy.log"
done
