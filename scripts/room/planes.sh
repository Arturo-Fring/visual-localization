#!/usr/bin/env bash
set -euo pipefail
source scripts/room/env.sh
v=$1
shift
for s in "$@";do
    "$C" "$H/planes.py" "$v" "$s"
    .lab/envs/opennavmap/bin/python "$H/build.py" "${v}_planes" "$s" sync
    "$C" "$H/build.py" "${v}_planes" "$s" fuse
    "$C" "$H/assess.py" "${v}_planes" "$s"
done
