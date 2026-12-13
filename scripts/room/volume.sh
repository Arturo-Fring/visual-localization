#!/usr/bin/env bash
set -euo pipefail
source scripts/room/env.sh
for a in "$@"; do
    /usr/bin/time -f 'seconds=%e peak_kb=%M' "$ML" "$H/volume.py" "${a%/*}" "${a#*/}"
done
