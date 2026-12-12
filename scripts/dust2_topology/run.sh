#!/usr/bin/env bash
# Рабочий каталог — корень research-lab. Существующие карты Atlas обязательны.
set -euo pipefail
source scripts/dust2_topology/env.sh
stage=${1:-check}
if (($#)); then shift; fi
if (($#==0)); then set -- mid court vault; fi
case "$stage" in
  test) "$C" "$L/regression.py" ;;
  build)
    "$C" "$L/collect.py" plan "$@"
    "$P" "$L/collect.py" passes "$@"
    for s in "$@"; do
        export MOTION_ROOT=$B/$s
        for script in frame terrain regions clearance viewpoints; do "$C" "$L/$script.py"; done
    done
    blender -b ../assets/dust2/dust2_layers.blend --python-exit-code 1 --python "$L/physics.py" -- "$@"
    for script in extract add sight banks offset; do bash "$L/$script.sh" "$@"; done
    for s in "$@"; do
        export MOTION_ROOT=$B/$s
        "$C" "$L/reserve.py"
        "$C" "$L/augment.py"
        "$G" "$L/augment.py" --test
    done
    "$P" "$L/collect.py" reserve "$@"
    for s in "$@"; do
        export MOTION_ROOT=$B/$s
        "$G" "$L/visual.py" pnp --reserve
        "$G" "$L/augment.py" --test --reserve
        "$G" "$L/online.py" --mode graph "$H/$s/offset/"{00000..00149}.png > "$H/$s/online.jsonl"
        "$G" "$L/online.py" --mode confirmed "$H/$s/reserve/"{00000..00149}.png > "$H/$s/confirmed.jsonl"
    done ;;
  evaluate)
    bash "$L/eval.sh" "$@"
    for s in "$@"; do
        export MOTION_ROOT=$B/$s
        "$C" "$L/localize.py" --offset
        "$C" "$L/accuracy.py" --offset >"$H/$s/offset.log"
        "$C" "$L/independence.py"
        "$C" "$L/swept.py"
        "$C" "$L/check.py"
        "$C" "$L/confirm.py"
    done ;;
  record)
    for s in "$@"; do
        export MOTION_ROOT=$B/$s
        "$R/python" "$L/view.py"
        "$R/rerun" rrd verify "$H/$s/topology.rrd"
        "$R/python" "$L/readback.py"
    done ;;
  check)
    "$C" "$L/regression.py"
    for s in "$@"; do
        export MOTION_ROOT=$B/$s
        "$C" "$L/check.py" > "$H/$s/secondary.log"
        "$C" "$L/confirm.py" > "$H/$s/confirm.log"
        "$R/rerun" rrd verify "$H/$s/topology.rrd"
        "$R/python" "$L/readback.py"
    done
    if (($#==3)); then "$C" "$L/compare.py"; fi ;;
  show) exec "$R/rerun" "$H/$1/topology.rrd" ;;
  *) echo 'test | build | evaluate | record | check | show [mid|court|vault]' >&2; exit 2 ;;
esac
