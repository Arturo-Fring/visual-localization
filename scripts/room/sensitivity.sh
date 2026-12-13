#!/usr/bin/env bash
set -euo pipefail
source scripts/room/env.sh
for v in ffs_cov floor_cov;do
    for s in office apartment_0;do
        "$C" "$H/strict.py" "$v" "$s"
        bash "$H/solve.sh" "${v}_strict" "$s"
    done
    bash "$H/spacing.sh" "${v}_strict_seed"
done
"$C" "$H/noise.py"
bash "$H/build.sh" noisy office apartment_0
bash "$H/solve.sh" noisy office apartment_0
