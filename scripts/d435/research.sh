#!/bin/bash
# Пилот уже рассчитан. Запускаем этапы последовательно из-за лимита RAM.
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
export RERUN_ANALYTICS_ENABLED=false
s=scripts/d435
p=.lab/d435/v2
mkdir -p "$p"
for site in lab1 lab2; do test -s ".lab/d435/$site/graph.npz"; done

if [[ ${1:-all} == all ]]; then
 "$s/run" windows.py >"$p/windows.log"
 "$s/networks.sh" pix vggt mapk mast
 "$s/run" colmap_window.py >"$p/sfm.log" 2>&1
 "$s/run" dense.py >"$p/icp.log"
 for mode in pilot prune dense; do "$s/refit" "$mode" >"$p/$mode.log"; done
 "$s/run" rescue.py >"$p/rescue.log"
 "$s/gpu" features_real.py >"$p/features.log"
 "$s/gpu" loops.py >"$p/loops.log"
 "$s/refit" aug >"$p/aug.log"
 "$s/run" benchmark.py >"$p/bench.log"
 "$s/run" control.py >"$p/control.log"
 "$s/run" ablation.py >"$p/ablation.log"
 "$s/run" visibility.py >"$p/visible.log"
 "$s/run" visibility.py mesh >"$p/mesh.log"
 "$s/run" observed.py >"$p/observed.log"
 "$s/gpu" moving.py >"$p/moving.log" 2>&1
 "$s/fresh.sh" >"$p/fresh2.log"
 "$s/run" verify_rgb.py
 "$s/run" evaluate.py "$p"/{fit,strict}.json >"$p/checked.log"
 "$s/run" rgbd_dev.py
 "$s/run" rgbd_dev.py wide
 "$s/run" blend.py
 "$s/run" evaluate.py "$p"/{rgb,rgbd,multi,blend}.json >"$p/rgbd.log"
elif [[ $1 != report ]]; then
 echo "Ожидается all или report" >&2
 exit 2
fi
"$s/run" diagnose_v2.py >"$p/diagnose.log"
"$s/run" maps_v2.py
for site in lab1 lab2; do "$s/run" rerun_v2.py "$site"; done
"$s/run" validate_v2.py | tee "$p/validate.log"
.lab/envs/rerun/bin/rerun rrd verify "$p"/*.rrd 2>&1 | tee "$p/verify.log"
