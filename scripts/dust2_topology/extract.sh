#!/usr/bin/env bash
set -eu
source scripts/dust2_topology/env.sh
for site in "$@"; do
  export MOTION_ROOT=$B/$site
  "$G" "$L/visual.py" ref passes
  "$G" "$L/visual.py" pnp
done
