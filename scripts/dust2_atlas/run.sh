#!/usr/bin/env bash
# Запуск из корня research-lab. Данные разделены по каталогам сцен.
set -euo pipefail
source scripts/dust2_atlas/env.sh
stage=${1:-check}
if (($#)); then shift; fi
if (($#==0)); then set -- mid court vault; fi
case "$stage" in
  generate)
    "$P" "$T/survey.py" plan "$@"
    "$P" "$T/survey.py" capture "$@"
    for site in "$@"; do MOTION_ROOT=$B/$site "$C" "$T/audit.py"; done ;;
  sparse)
    bash "$T/baseline.sh" "$@"
    bash "$T/offline.sh" "$@" ;;
  networks)
    for site in "$@"; do
        export MOTION_ROOT=$B/$site
        bash "$T/models.sh" "$site" full pix da3 mapk vggt
        bash "$T/models.sh" "$site" pilot map
        for tag in mslam msfm; do
            "$U/mast3r/.venv/bin/python" -u "$T/mast.py" "$tag" 12 >"$MOTION_ROOT/$tag.log" 2>&1
        done
    done ;;
  maps) bash "$T/transfer_maps.sh" "$@" ;;
  evaluate)
    bash "$T/evaluate.sh" "$@"
    for site in "$@"; do
        export MOTION_ROOT=$B/$site
        "$C" "$T/score.py" local map mslam msfm
        if [[ $site == mid ]]; then
            "$C" "$T/consensus.py" loops da3 adjust
            "$C" "$T/score.py" map adjust
        fi
    done ;;
  diagnostics)
    bash "$T/closure.sh" "$@"
    bash "$T/repeat.sh" "$@"
    bash "$T/revisit.sh" ;;
  record)
    for site in "$@"; do
        export MOTION_ROOT=$B/$site
        "$C" "$T/places.py" build
        "$G" "$T/places.py" rgb "$MOTION_ROOT"/queries/*.png >"$MOTION_ROOT/clean/live.jsonl"
        "$C" "$T/native.py"
        "$G" "$T/failures.py"
        "$C" "$T/score.py" map flat
        "$C" "$T/margin.py"
        "$R/python" "$T/view.py"
        "$R/rerun" rrd verify "$MOTION_ROOT/atlas.rrd"
        "$R/python" "$T/readback.py"
    done ;;
  check)
    "$P" "$S/check_sim.py" --render
    bash "$T/blind.sh" "$@"
    "$P" "$T/survey.py" plan
    for site in "$@"; do
        export MOTION_ROOT=$B/$site
        "$C" "$T/check.py"
        "$R/rerun" rrd verify "$MOTION_ROOT/atlas.rrd"
    done ;;
  evidence)
    "$C" "$T/evidence.py"
    bash "$T/versions.sh" >docs/lab_evidence/dust2-atlas/versions.txt ;;
  show) exec "$R/rerun" "$B/$1/atlas.rrd" ;;
  *) echo "Неизвестный этап $stage" >&2; exit 2 ;;
esac
