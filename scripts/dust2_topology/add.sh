#!/usr/bin/env bash
set -eu
source scripts/dust2_topology/env.sh
"$P" "$L/collect.py" shots "$@"
for s in "$@"; do MOTION_ROOT=$B/$s "$G" "$L/visual.py" shots;done
