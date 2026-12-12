#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
here=$(cd -- "$(dirname -- "$0")" && pwd)
lab=$(cd -- "$here/../.." && pwd)
output="$lab/.lab/dust2/routes"
mkdir -p "$output"
scene="$lab/../assets/dust2/dust2_layers.blend"
config=$(realpath -- "${1:-"$here/routes.json"}")
cd "$lab"
if [[ ! -f "$output/grid.json" ]]; then
  blender -b "$scene" -t 5 --python-exit-code 1 --python "$here/audit.py" -- --config "$config" --grid-only
fi
if [[ ! -f "$output/grid-connected.json" ]]; then
  blender -b "$scene" -t 5 --python-exit-code 1 --python scripts/lab_verify_dust2_connectors.py -- \
    --audit "$output/grid.json" --output "$output/grid-connected.json" --max-length 3
fi
blender -b "$scene" -t 5 --python-exit-code 1 --python "$here/audit.py" -- --config "$config" --connected
"$lab/.lab/envs/rerun/bin/python" "$here/render.py" --config "$config"
"$lab/.lab/envs/rerun/bin/rerun" rrd verify "$output/dust2-routes.rrd"
