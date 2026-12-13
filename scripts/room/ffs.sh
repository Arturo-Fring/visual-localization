#!/usr/bin/env bash
set -euo pipefail
source scripts/room/env.sh
for folder in .lab/envs/pi3-cuda/lib/python3.12/site-packages/nvidia/*/lib;do
    export LD_LIBRARY_PATH="$folder:${LD_LIBRARY_PATH:-}"
done
PYTHONPATH="$U/ort:$PYTHONPATH" "$G" "$H/ffs.py" "$@"
