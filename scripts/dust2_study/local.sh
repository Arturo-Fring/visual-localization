#!/usr/bin/env bash
# Simulator-only replay. The original wheel-linked.json remains unchanged.
set -euo pipefail
cd -- "$(dirname -- "$0")"
lab=${DUST2_LAB_ROOT:-$(realpath ../..)}
bin="$lab/.lab/envs/rerun/bin"
out=${DUST2_STUDY:-"$lab/.lab/dust2/study"}
test -s "$out/wheel-linked.json" && test -s "$out/wheel-report.json" || {
    echo 'Build the wheel baseline first with wheel.sh' >&2
    exit 1
}
blender -b "$lab/../assets/dust2/dust2_layers.blend" -t 4 --python-exit-code 1 --python patches.py
"$bin/python" check_local.py
for variant in dust-only local; do
    "$bin/python" wheel_view.py --variant "$variant"
    "$bin/rerun" rrd verify "$out/dust2-$variant.rrd"
done
