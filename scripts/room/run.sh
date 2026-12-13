#!/usr/bin/env bash
# Запускать из research-lab. Сборка требует локальных исходных данных Atlas и Transfer.
set -euo pipefail
source scripts/room/env.sh
export RERUN_ANALYTICS_ENABLED=false
mkdir -p "$U"
mode=${2:-stereo}
site=${3:-apartment_0}
folder="$U/maps/$mode/$site"
sites=(apartment_0 office)
views=(stereo/apartment_0 sensor/apartment_0 sfm/apartment_0 dust/court stereo/office sensor/office)
shows=(stereo/apartment_0 stereo/office sensor/apartment_0 sensor/office dust/court)
case "${1:-show}" in
  show) exec "$R/rerun" "$folder/${4:-room}.rrd" ;;
  edit) "$C" "$H/editor.py" "$mode/$site"
        xdg-open "$folder/review.html" ;;
  apply) "$R/python" "$H/record.py" "$mode" "$site" "${4:?Нужен JSON}"
         "$R/rerun" rrd verify "$folder/operator.rrd"
         "$R/python" "$H/verify.py" "$mode/$site/operator" ;;
  path) "$C" "$H/route.py" "$mode" "$site" "${@:4}" ;;
  live) "$G" "$H/online.py" "$mode" "${3:-$U/test/apartment_0}" "${4:-120}" ;;
  verify)
    "$C" "$H/check.py"
    for a in "${shows[@]}";do "$R/rerun" rrd verify "$U/maps/$a/room.rrd";done
    "$R/python" "$H/verify.py" "${shows[@]}" ;;
  sensors)
    bash "$H/acquire.sh"
    for s in "${sites[@]}";do "$P" "$H/rig.py" "$s";done
    "$C" "$H/stereo.py" "${sites[@]}"
    bash "$H/ffs.sh" 5000 "${sites[@]}"
    MPLCONFIGDIR="$U/mpl" "$G" "$H/mono.py" "${sites[@]}"
    "$C" "$H/lines.py" "${sites[@]}"
    for v in mono floor rgbd sgbm ffs;do
        if [[ $v == floor ]];then "$C" "$H/height.py" "${sites[@]}";fi
        bash "$H/build.sh" "$v" "${sites[@]}"
        "$C" "$H/assess.py" "$v" "${sites[@]}"
    done
    bash "$H/solve.sh" rgbd "${sites[@]}"
    bash "$H/planes.sh" sgbm "${sites[@]}"
    bash "$H/solve.sh" sgbm_planes "${sites[@]}"
    for v in sgbm floor ffs;do bash "$H/uncertainty.sh" "$v" "${sites[@]}";done
    for s in "${sites[@]}";do
        .lab/envs/opennavmap/bin/python "$H/consensus.py" sgbm_cov_planes_seed "$s" order
        "$C" "$H/assess.py" sgbm_cov_planes_seed_order "$s"
        "$C" "$H/strict.py" sgbm_cov "$s"
        bash "$H/solve.sh" sgbm_cov_strict "$s"
    done
    bash "$H/spacing.sh" sgbm_cov_strict_seed rgbd_seed floor_cov_planes_seed ffs_cov_planes_seed
    bash "$H/sensitivity.sh"
    "$C" "$H/compile_map.py" dust sfm stereo sensor single neural ;;
  hold)
    "$C" "$H/hold.py" plan
    "$P" "$H/hold.py" capture
    "$C" "$H/hold.py" keys
    PYTHONPATH="$W/lib:$PYTHONPATH" "$G" "$H/hold.py" images
    "$P" "$H/targets.py" ;;
  surfaces)
    bash "$H/paint.sh"
    bash "$H/volume.sh" "${views[@]}"
    "$C" "$H/paint.py" "${views[@]}"
    for m in dust/court sensor/office stereo/office;do
        "$ML" "$H/preview.py" "${m%/*}" "${m#*/}"
        "$C" "$H/paint.py" --preview "$m"
    done
    "$C" "$H/floorplan.py" "${views[@]}"
    "$C" "$H/places.py" "${views[@]}"
    "$C" "$H/roads.py" "${views[@]}"
    "$C" "$H/editor.py" "${shows[@]}"
    "$C" "$H/views.py" "${views[@]}" ;;
  infer)
    "$G" "$H/match_room.py" dev stereo sensor
    bash "$H/observations.sh" stereo/dev sensor/dev
    "$C" "$H/train.py"
    "$G" "$H/match_room.py" test dust stereo sensor sfm single neural
    bash "$H/observations.sh" dust/test stereo/test sensor/test sfm/test single/test neural/test
    "$C" "$H/score.py" stereo sensor dust sfm single neural
    "$C" "$H/integrated.py" stereo sensor
    "$C" "$H/recovery.py"
    "$G" "$H/online.py" stereo "$U/test/apartment_0" 120 > "$U/live.jsonl" ;;
  probes)
    for action in refine probe_score;do
        "$C" "$H/$action.py" stereo/apartment_0 sensor/apartment_0 sensor/office stereo/office
    done ;;
  record) bash "$H/record.sh" "${shows[@]}" ;;
  evidence) "$C" "$H/evidence.py" ;;
  all)
    for stage in sensors hold surfaces infer probes record verify evidence;do
        bash "$H/run.sh" "$stage"
    done ;;
  *) echo 'show | edit | apply | path | live | sensors | hold | surfaces | infer | probes | record | verify | evidence | all' >&2;exit 2 ;;
esac
