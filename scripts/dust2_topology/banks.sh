#!/usr/bin/env bash
set -eu
source scripts/dust2_topology/env.sh
for s in "$@"; do MOTION_ROOT=$B/$s "$G" "$L/compact.py"; done
