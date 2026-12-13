#!/usr/bin/env bash
set -euo pipefail
source scripts/room/env.sh
v=$1
shift
for s in "$@"; do
    for stage in pairs verify sync fuse; do
        runner=$C
        if [[ $stage == sync ]];then runner=.lab/envs/opennavmap/bin/python;fi
        echo "$v $s $stage"
        /usr/bin/time -f 'seconds=%e peak_kb=%M' "$runner" "$H/build.py" "$v" "$s" "$stage"
    done
done
