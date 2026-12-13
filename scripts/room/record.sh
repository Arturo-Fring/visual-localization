#!/usr/bin/env bash
set -euo pipefail
source scripts/room/env.sh
export RERUN_ANALYTICS_ENABLED=false
for a in "$@"; do
    "$R/python" "$H/record.py" "${a%/*}" "${a#*/}"
    "$R/rerun" rrd verify "$U/maps/$a/room.rrd"
done
