#!/usr/bin/env bash
set -eu
source scripts/dust2_topology/env.sh
for s in "$@"; do MOTION_ROOT=$B/$s "$C" "$L/sight.py";done
"$P" "$L/collect.py" sight "$@"
for s in "$@";do MOTION_ROOT=$B/$s "$G" "$L/visual.py" sight;done
