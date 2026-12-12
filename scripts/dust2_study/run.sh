#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
cd -- "$(dirname -- "$0")"
lab=${DUST2_LAB_ROOT:-$(realpath ../..)}
data=${DUST2_REFINEMENT:-"$lab/.lab/dust2/refinement"}
out=${DUST2_STUDY:-"$lab/.lab/dust2/study"}
bin="$lab/.lab/envs/rerun/bin"
scene="$lab/../assets/dust2/dust2_layers.blend"
mkdir -p "$data" "$out"
if [[ ${1:-} == --refine ]]; then
    for name in t_path b_doors mid_down t_tunnels a_barrels; do
        blender -b "$scene" -t 4 --python-exit-code 1 --python refine.py -- --only "$name" --output "$data/$name.json"
    done
    blender -b "$scene" -t 4 --python-exit-code 1 --python refine.py -- --windows micro.json --output "$data/micro-results.json"
    "$bin/python" combine.py
fi
"$bin/python" verify.py
"$bin/python" coverage.py
"$bin/python" plan.py
blender -b "$scene" -t 4 --python-exit-code 1 --python smooth.py
"$bin/python" display.py
"$bin/rerun" rrd verify "$out/dust2-study.rrd"
