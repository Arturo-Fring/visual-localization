#!/usr/bin/env bash
# Run from research-lab. Existing datasets, weights and environments stay local.
set -euo pipefail
source scripts/survey_lab/env.sh
folder="$E/rerun"
case "${1:-open}" in
  open)
    shift || true
    if ((!$#)); then set -- map-base stations query mixed edges-apartment_0 office-submaps-base edges-office; fi
    files=()
    for item in "$@"; do files+=("$folder/$item.rrd"); done
    exec "$R/rerun" "${files[@]}" ;;
  desk) shift; exec bash scripts/studio/run.sh desk survey "$@" ;;
  build) shift; exec "$C" "$Z/build.py" "$@" ;;
  localize) shift; exec "$C" "$Z/localize.py" "$@" ;;
  score) exec bash "$Z/score.sh" ;;
  geometry)
    "$C" "$Z/navigation.py"
    "$C" "$I/source_mesh.py" survey
    test -s "$U/paint.so" || bash "$H/paint.sh"
    "$C" "$I/background.py" survey
    "$C" "$Z/route_eval.py"
    "$C" "$Z/route.py" base 30 15 ;;
  route)
    "$C" "$Z/route.py" "${2:-base}" "${3:-30}" "${4:-15}"
    "$R/python" "$Z/viewer.py" map "${2:-base}"
    exec "$R/rerun" "$folder/map-${2:-base}.rrd" ;;
  case)
    job=${2:-office/submaps/base}
    frame=${3:-123}
    "$R/python" "$Z/viewer.py" query "$job" --frame "$frame"
    name=${job//\//-}
    if [[ "$job" == apartment_0/full/base ]];then name=query;fi
    exec "$R/rerun" "$folder/$name-$frame.rrd" ;;
  record) shift; exec "$R/python" "$Z/viewer.py" "$@" ;;
  record-all)
    "$R/python" "$Z/mixed_view.py"
    "$R/python" "$Z/viewer.py" map
    "$R/python" "$Z/viewer.py" stations
    "$R/python" "$Z/viewer.py" edges
    "$R/python" "$Z/viewer.py" edges office/submaps
    for job in apartment_0/full/base office/submaps/base office/submaps/door chess/submaps/base; do
      "$R/python" "$Z/viewer.py" query "$job"
    done ;;
  check)
    "$R/rerun" rrd verify "$folder"/*.rrd
    "$R/python" "$Z/verify_view.py" ;;
  *) echo "open desk build localize score geometry route case record record-all check" >&2;exit 2 ;;
esac
