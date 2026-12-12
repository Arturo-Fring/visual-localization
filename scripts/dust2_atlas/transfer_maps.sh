#!/usr/bin/env bash
set -eu
source scripts/dust2_atlas/env.sh
for site in "$@"; do
    export MOTION_ROOT=$B/$site
    "$C" "$T/vslam.py" > "$MOTION_ROOT/sl4_spark.log" 2>&1
    "$C" "$T/bridges.py" mapk pix da3 vggt
    for m in pix mapk da3 vggt; do
        "$C" "$T/layers.py" "$m"
        "$C" "$T/calibrate.py" "$m"
    done
done
