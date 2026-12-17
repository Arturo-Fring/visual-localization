#!/usr/bin/env bash
# Запуск из research-lab. Существующие карты ROOM остаются только для чтения.
set -euo pipefail
source scripts/studio/env.sh
keys=(replica office dust replica-d office-d replica-m)
sites=(apartment_0 office court)
action=${1:-show}
if [[ "$action" == relay ]]; then exec bash scripts/relay/run.sh "${@:2}";fi
key=${2:-replica}
name=${3:-base}
if [[ "$action" == restore ]];then exec "$C" "$I/profiles.py" --restore "${2:?Нужен файл JSON}";fi
case "$key" in
  joint|joint-office|survey) [[ "$action" == desk ]] || { echo "Для Rerun используйте scripts/survey_lab/run.sh" >&2; exit 2; } ;;
  replica|office|dust|replica-d|office-d|replica-m) ;;
  *) echo "Сборки: ${keys[*]}" >&2;exit 2 ;;
esac
[[ "$action" == desk || "$name" =~ ^[a-z0-9_-]{1,48}$ ]] || exit 2
folder="$V/$key/profiles/$name"
case "$action" in
  desk) exec "$C" "$I/desk.py" "$key" "${@:3}" ;;
  prepare)
    test -s "$U/paint.so" || bash "$H/paint.sh"
    "$C" "$I/profiles.py" "${keys[@]}"
    for build in "${keys[@]}";do
      if [[ ! -s "$V/$build/original.npz" ]];then "$C" "$I/source_mesh.py" "$build";fi
      "$C" "$I/background.py" "$build"
    done ;;
  drives)
    for site in "${sites[@]}";do
      if [[ ! -s "$V/drives/$site/dt.npy" ]];then "$C" "$I/drive.py" plan "$site";fi
      "$P" "$I/drive.py" render "$site"
    done ;;
  infer)
    if [[ ! -s "$V/$key/stream.jsonl.gz" ]];then "$G" "$I/stream.py" "$key";fi
    "$C" "$I/audit_drive.py" "$key" ;;
  record|atlas)
    opts=()
    if [[ "$action" == atlas ]];then opts+=(--map);fi
    "$R/python" "$I/exhibit.py" "$key" "$name" "${opts[@]}" ;;
  show|map)
    file="$folder/study.rrd"
    if [[ "$action" == map || ( "$name" != base && ! -s "$file" ) ]];then
      file="$folder/atlas.rrd"
      if [[ ! -s "$file" ]];then bash "$I/run.sh" atlas "$key" "$name";fi
    elif [[ ! -s "$file" ]];then bash "$I/run.sh" record "$key" "$name";fi
    exec "$R/rerun" "$file" ;;
  verify)
    "$R/rerun" rrd verify "$folder/study.rrd"
    "$R/python" "$I/verify.py" "$key" "$name" ;;
  check) "$C" "$I/checks.py" ;;
  evidence) "$C" "$I/evidence.py" ;;
  all)
    for stage in prepare drives;do bash "$I/run.sh" "$stage";done
    for build in "${keys[@]}";do
      for stage in infer record verify;do bash "$I/run.sh" "$stage" "$build";done
    done
    bash "$I/run.sh" evidence ;;
  *) echo 'relay | desk | restore | prepare | drives | infer | record | atlas | show | map | verify | check | evidence | all' >&2;exit 2 ;;
esac
