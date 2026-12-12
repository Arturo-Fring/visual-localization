#!/usr/bin/env bash
set -euo pipefail
source scripts/dust2_atlas/env.sh
for site in "$@"; do
    export MOTION_ROOT="$B/$site"
    "$C" -c 'import numpy as np,os;from pathlib import Path;p=Path(os.environ["MOTION_ROOT"]);assert len(list((p/"rgb").glob("*.png")))==len(np.load(p/"eval/plan.npz")["poses"])'
    bash "$S/run.sh" build
done
