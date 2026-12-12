#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
lab=${DUST2_LAB_ROOT:-$(realpath ../..)}
bin="$lab/.lab/envs/rerun/bin"
out=${DUST2_STUDY:-"$lab/.lab/dust2/study"}
mkdir -p "$out"
blender -b "$lab/../assets/dust2/dust2_layers.blend" -t 4 --python-exit-code 1 --python wheel.py
blender -b "$lab/../assets/dust2/dust2_layers.blend" -t 4 --python-exit-code 1 --python wheel_links.py
"$bin/python" wheel_view.py
"$bin/rerun" rrd verify "$out/dust2-wheel.rrd"
