#!/usr/bin/env bash
set -euo pipefail
source scripts/room/env.sh
v=$1
shift
for s in "$@";do
    "$C" "$H/uncertainty.py" "$v" "$s"
    "$C" "$H/planes.py" "${v}_cov" "$s"
    bash "$H/solve.sh" "${v}_cov_planes" "$s"
done
