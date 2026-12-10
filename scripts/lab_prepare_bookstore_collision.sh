#!/usr/bin/env bash
# Развернуть оригинальный SDF и экспортировать collision DAE без запуска Gazebo.
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cache_dir="$repo_dir/.lab/cache"
mkdir -p "$cache_dir/collision-ply"

podman exec --user arthur-u ros1-nvidia bash -lc '
  source /opt/ros/noetic/setup.bash
  export GAZEBO_MODEL_PATH=/home/arthur-u/uirs/research-lab/.lab/sources/worlds/aws-bookstore/models
  gz sdf -p /home/arthur-u/uirs/research-lab/.lab/sources/worlds/aws-bookstore/worlds/bookstore.world \
    > /home/arthur-u/uirs/research-lab/.lab/cache/bookstore-expanded.sdf \
    2> /home/arthur-u/uirs/research-lab/.lab/cache/bookstore-sdf-warnings.log
'

PYTHONPATH="$repo_dir" "$repo_dir/.lab/envs/cpu-geometry/bin/python" - "$cache_dir" "$repo_dir" <<'PY'
from pathlib import Path
import sys

from uirs.maps.collision_control import instances_from_expanded_sdf

cache, repo = map(Path, sys.argv[1:])
instances = instances_from_expanded_sdf(
    cache / "bookstore-expanded.sdf", repo / ".lab/sources/worlds/aws-bookstore"
)
paths = sorted({item.mesh_path for item in instances if item.mesh_path.exists()})
(cache / "bookstore-collision-paths.txt").write_text(
    "\n".join(str(path) for path in paths) + "\n"
)
print(f"Collision: {len(instances)} экземпляров, {len(paths)} исходных мешей, "
      f"{sum(not item.mesh_path.exists() for item in instances)} отсутствует")
PY

podman exec --user arthur-u ros1-nvidia bash -lc '
  set -e
  base=/home/arthur-u/uirs/research-lab/.lab/cache
  g++ -O2 -std=c++17 /home/arthur-u/uirs/research-lab/scripts/assimp_collision_to_ply.cpp \
    -lassimp -o "$base/assimp_collision_to_ply"
  while IFS= read -r mesh_path; do
    model_name=$(basename "$(dirname "$(dirname "$mesh_path")")")
    "$base/assimp_collision_to_ply" "$mesh_path" \
      "$base/collision-ply/$model_name.ply" >/dev/null
  done < "$base/bookstore-collision-paths.txt"
'
