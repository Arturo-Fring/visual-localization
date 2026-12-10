#!/usr/bin/env bash
# Использовать только уже установленные пакеты; окружения на диске не изменять.
set -euo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"
export PYTHONPATH="$repo_dir:$repo_dir/.lab/envs/cpu-geometry/lib/python3.12/site-packages:$repo_dir/.lab/envs/local-matching/lib/python3.12/site-packages:$repo_dir/.lab/envs/scene-geometry/lib/python3.12/site-packages"
export MPLCONFIGDIR="$repo_dir/.lab/cache/matplotlib"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
.lab/envs/test-tools/bin/python -m pytest tests --ignore=tests/test_poselib_pose.py -q
PYTHONPATH="$repo_dir" .lab/envs/pose-solvers/bin/python -m pytest tests/test_poselib_pose.py -q
