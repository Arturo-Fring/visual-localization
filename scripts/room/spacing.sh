#!/usr/bin/env bash
set -euo pipefail
source scripts/room/env.sh
for v in "$@"; do
    for s in office apartment_0;do
        .lab/envs/opennavmap/bin/python "$H/spacing.py" "$v" "$s"
        "$C" "$H/build.py" "${v}_regular" "$s" fuse
        "$C" "$H/assess.py" "${v}_regular" "$s"
    done
done
