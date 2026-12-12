#!/usr/bin/env bash
set -eu
source scripts/dust2_atlas/env.sh
export MOTION_ROOT=$B/mid
"$G" "$T/revisit.py" pix
"$U/mast3r/.venv/bin/python" "$T/revisit.py" mslam
for s in mid court vault; do
    export MOTION_ROOT=$B/$s
    "$C" "$T/revisit.py" assemble
    "$C" "$T/revisit.py" evaluate
    "$C" "$T/score.py" map retry
done
