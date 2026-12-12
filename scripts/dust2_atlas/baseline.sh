#!/usr/bin/env bash
set -euo pipefail
source scripts/dust2_atlas/env.sh
for site in "$@"; do
    export MOTION_ROOT="$B/$site"
    bash "$S/run.sh" build
done
