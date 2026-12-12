#!/usr/bin/env bash
set -eu
source scripts/dust2_topology/env.sh
for s in "$@"; do MOTION_ROOT=$B/$s "$C" "$L/offset.py";done
"$P" "$L/collect.py" offset "$@"
for s in "$@"; do
    export MOTION_ROOT=$B/$s
    "$G" "$L/visual.py" offset
    "$G" "$L/visual.py" pnp --offset
    "$G" "$L/compact.py" --offset
done
