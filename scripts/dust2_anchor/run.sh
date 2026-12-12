#!/usr/bin/env bash
# Запуск из любого каталога. Пакеты рендера живут только в каталоге опыта.
set -euo pipefail
cd "$(dirname "$0")/../.."
D=.lab/dust2/anchor
S=scripts/dust2_anchor
P=.lab/envs/local-matching/bin/python
G=.lab/envs/pi3-cuda/bin/python
R=.lab/envs/rerun/bin
export PYTHONPATH="$D/deps:.:scripts:$S" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
action=${1:-check}
if [ "$#" -gt 0 ]; then shift; fi
bench() {
    local method=$1 layouts=$2 layout split
    shift 2
    "$G" "$S/run.py" "$method" "$layouts" "$@"
    for layout in ${layouts//,/ }; do
        for split in "$@"; do
            "$P" "$S/score.py" "${method}_${layout}_$split"
        done
    done
}
case "$action" in
    rgb) exec "$G" "$S/live.py" "$@" ;;
    show) exec "$R/rerun" "$D/localization.rrd" ;;
    record) "$R/python" "$S/view.py"; "$R/rerun" rrd verify "$D/localization.rrd" ;;
    capture)
        mkdir -p "$D"
        if ! "$P" -c 'import moderngl' 2>/dev/null; then
            uv pip install --python "$P" --target "$D/deps" moderngl==5.13.0 glcontext==3.2.0
        fi
        "$P" "$S/raster.py"
        "$P" "$S/sample.py" plan capture
        "$P" "$S/drive.py"
        "$P" "$S/drive.py" extra
        "$P" "$S/archive.py"
        "$P" "$S/graph.py"
        ;;
    features)
        "$P" "$S/features.py" survey dev dev_stress cross test test_stress drive extra
        "$G" "$S/run.py" build
        "$G" "$S/run.py" build xfeat
        ;;
    develop)
        for tag in v1 v2 x1 x2 final; do bench "$tag" full dev dev_stress cross; done
        bench v3 full,wide,dense dev dev_stress cross
        ;;
    evaluate)
        bench final full,wide,dense test test_stress
        for tag in noisy v1 v2 x1; do bench "$tag" full test test_stress; done
        bench final full drive extra
        "$G" "$S/live.py" "$D"/test/*.png --save "$D/live.json"
        ;;
    transfer)
        "$G" "$S/transfer.py"
        "$G" "$S/domain.py"
        "$G" "$S/glue.py" cross
        "$G" "$S/glue.py" archive
        "$G" "$S/live.py" --camera .lab/dust2/global-survey/sensor/camera.json --save "$D/base_full_archive.json" "$D"/archive/*.png
        ;;
    check)
        "$G" "$S/test_anchor.py"
        "$G" "$S/audit.py"
        "$R/rerun" rrd verify "$D/localization.rrd"
        "$R/python" "$S/inspect_rrd.py"
        ;;
    all)
        for stage in capture features develop evaluate transfer; do bash "$S/run.sh" "$stage"; done
        "$G" "$S/audit.py"
        bash "$S/run.sh" record
        bash "$S/run.sh" check
        ;;
    *) echo 'capture | features | develop | evaluate | transfer | check | record | show | rgb | all' >&2; exit 2 ;;
esac
