#!/usr/bin/env bash
# Выполнять из research-lab. Ветки просмотра не запускают эксперименты.
set -euo pipefail
source scripts/survey_lab/env.sh
export J="$Z/joint" B="$E/joint"
export PYTHONPATH="$J:$PYTHONPATH"
dest="$B/rerun"
action=${1:-open}
shift || true
case "$action" in
  open)
    if ((!$#));then set -- office2-map-base office2-queries office-stations office-edges office-Q123;fi
    recordings=()
    for item in "$@"; do recordings+=("$dest/$item.rrd"); done
    exec "$R/rerun" "${recordings[@]}" ;;
  desk)
    case "${1:-office}" in
      office|office2) key=joint-office ;;
      apartment_0) key=joint ;;
      *) exit 2 ;;
    esac
    exec bash scripts/studio/run.sh desk "$key" "${@:2}" ;;
  locate) exec "$C" "$J/destination.py" "$@" ;;
  record) exec "$R/python" "$J/desk_view.py" "$@" ;;
  map|edge|case|stations)
    site=${1:?office, office2 или apartment_0}
    shift
    case "$action" in
      map) suffix=map-${1:-base} ;;
      edge) suffix=${1:+E$1}; suffix=${suffix:-edges} ;;
      stations) suffix=${1:+S$1}; suffix=${suffix:-stations} ;;
      case) suffix=${1:+Q$1}; suffix=${suffix:-queries} ;;
    esac
    "$R/python" "$J/desk_view.py" "$site" "$action" "$@"
    exec "$R/rerun" "$dest/$site-$suffix.rrd" ;;
  record-all)
    for site in office apartment_0 office2;do
      "$R/python" "$J/desk_view.py" "$site" map
      "$R/python" "$J/desk_view.py" "$site" case
      if [[ $site != office2 ]];then
        "$R/python" "$J/desk_view.py" "$site" stations
        "$R/python" "$J/desk_view.py" "$site" edge
      fi
    done
    "$R/python" "$J/desk_view.py" office case 123
    "$R/python" "$J/desk_view.py" office stations 103 ;;
  check)
    "$C" "$J/check_joint.py"
    "$R/rerun" rrd verify "$dest"/*.rrd
    "$R/python" "$J/readback.py" ;;
  reproduce)
    mkdir -p "$B" docs/lab_evidence/joint
    n=rgbd_dataset_freiburg1_xyz
    if [[ ! -s "$E/tum/$n/rgb.txt" ]];then
      curl -fLsS --retry 3 -C - "https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg1/$n.tgz" -o "$E/tum/$n.tgz"
      echo "a0236d97b8c30cd93b653656d2b6c293ff7c982a4130ef2a1a8beecdb124ef98  $E/tum/$n.tgz" | sha256sum -c
      tar --no-same-owner -C "$E/tum" -xzf "$E/tum/$n.tgz"
    fi
    "$C" "$J/prepare.py" plan
    "$P" "$J/prepare.py" render
    "$C" -c 'from sensors import Sensor;from build import build;build("dust","submaps",Sensor)'
    "$C" "$Z/build.py" 1_xyz/submaps
    sites=(apartment_0 office chess dust 1_room 3_walking_xyz 1_xyz)
    for tool in chain tangent reconstruct audit_map; do "$C" "$J/$tool.py" "${sites[@]}";done
    "$C" "$J/physical.py" joint joint-office
    "$C" "$I/source_mesh.py" joint joint-office
    for key in joint joint-office;do "$C" "$I/background.py" "$key";done
    sites+=(office2)
    "$C" "$J/budget.py" "${sites[@]}"
    "$C" "$J/appearance.py" global office apartment_0
    "$C" "$J/decisions.py" "${sites[@]}"
    "$C" "$J/appearance.py" patch "${sites[@]}"
    "$C" "$J/scores.py" "${sites[@]}"
    "$C" "$J/stress_checks.py"
    for mode in forced 1-base 5-base 5-fresh 12-base 12-fresh; do "$C" "$J/refresh.py" "$mode";done
    "$C" "$J/destination.py" office "$B/drives/office/rgb/00000.png" 170
    "$C" "$J/destination.py" apartment_0 .lab/room/test/apartment_0/rgb/00000.png 14
    for site in office apartment_0;do cp "$B/$site/request.json" "$B/$site/example-request.json";done
    bash "$0" record-all
    bash "$0" check ;;
  *) echo "open desk locate map case edge stations record record-all check reproduce" >&2; exit 2 ;;
esac
