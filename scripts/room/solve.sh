#!/usr/bin/env bash
set -euo pipefail
source scripts/room/env.sh
v=$1
shift
for s in "$@"; do
    "$C" "$H/odometry.py" "$v" "$s" seed
    .lab/envs/opennavmap/bin/python "$H/solve.py" "${v}_seed" "$s"
    "$C" "$H/build.py" "${v}_seed" "$s" fuse
    "$C" "$H/assess.py" "${v}_seed" "$s"
done
