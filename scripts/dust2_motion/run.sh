#!/usr/bin/env bash
# Воспроизведение на стенде Dust II Anchor. Отдельный каталог для нового потока.
set -euo pipefail
cd "$(dirname "$0")/../.."
export C=.lab/envs/da3-small-cpu/bin/python D=.lab/dust2/motion S=scripts/dust2_motion
export A=.lab/dust2/anchor P=.lab/envs/local-matching/bin/python G=.lab/envs/pi3-cuda/bin/python R=.lab/envs/rerun/bin
export PYTHONPATH="$D/deps:$A/deps:.:scripts:$S:scripts/dust2_anchor" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
action=${1:-check}
if [ "$#" -gt 0 ]; then shift; fi
if [[ -n ${MOTION_ROOT:-} ]]; then
    case "$action" in
        build|rgb) D=$MOTION_ROOT ;;
        *) echo "MOTION_ROOT используется только с build и rgb" >&2; exit 2 ;;
    esac
fi
sfm_map() {
    local tag=$1
    if [[ -s "$D/$tag/sparse.npz" ]]; then return; fi
    if [[ ! -s "$D/$tag/matches.npz" ]]; then "$G" "$S/pairs.py" "$@"; fi
    /usr/bin/time -v "$C" "$S/map_sfm.py" "$tag" > "$D/$tag.log" 2>&1
    "$C" "$S/export.py" "$tag"
}
development() {
    "$G" "$S/locate.py" "$@"
    "$C" "$S/evaluate.py" "$@"
}
case "$action" in
    rgb) exec "$G" "$S/live.py" "$@" ;;
    show) exec "$R/rerun" "$D/${1:-survey}.rrd" ;;
    build) sfm_map loops 8 18; "$C" "$S/space.py" --topology-only ;;
    capture)
        mkdir -p "$D"/{rgb,z,eval,queries}
        "$P" "$S/sim.py"
        "$C" "$S/control.py"
        ;;
    maps)
        sfm_map temporal 8 0
        sfm_map loops 8 18
        sfm_map control 1 28
        sfm_map dense 4 18
        ;;
    layers)
        "$G" -u "$S/neural.py" pi
        "$G" -u "$S/neural.py" pix
        "$C" "$S/merge.py" wheel depth pi_layer pix_layer
        "$C" "$S/windows.py" pi pix
        "$C" "$S/metric.py"
        "$C" "$S/geometry_score.py"
        "$C" "$S/space.py"
        "$C" "$S/grid_score.py"
        ;;
    dev)
        development temporal,loops,control,wheel,depth,pi_layer,pix_layer raw,high,checked dev
        development loops,dense,control safe,mean dev
        development direct,prior raw,safe dev
        "$C" "$S/evaluate.py" anchor base dev
        ;;
    final)
        bash "$S/final.sh"
        "$G" "$S/live.py" "$D"/queries/[0-9]*.png > "$D/live.jsonl"
        ;;
    repeat)
        mkdir -p "$D/rebuild"
        if [[ ! -e "$D/rebuild/rgb" ]]; then ln -s ../rgb "$D/rebuild/rgb"; fi
        cp "$D/K.npy" "$D/rebuild/"
        MOTION_ROOT="$D/rebuild" bash "$S/run.sh" build
        MOTION_ROOT="$D/rebuild" bash "$S/run.sh" rgb "$D"/queries/[0-9]*.png > "$D/rebuild/new.jsonl"
        "$C" "$S/repeat.py"
        ;;
    drive)
        "$C" "$S/drive.py" plan
        "$P" "$S/drive.py" capture
        for i in 0 1 2 3; do "$G" "$S/live.py" "$D/pass$i"/*.png > "$D/pass$i.jsonl"; done
        ;;
    record)
        for tag in survey localization drive; do "$R/python" "$S/view.py" "$tag"; done
        ;;
    check)
        "$P" "$S/check_sim.py"
        "$C" "$S/check_motion.py"
        for tag in survey localization drive; do "$R/rerun" rrd verify "$D/$tag.rrd"; done
        "$R/python" "$S/readback.py"
        "$C" "$S/audit.py"
        ;;
    *) echo 'capture | build | maps | layers | dev | final | repeat | drive | record | check | rgb | show' >&2; exit 2 ;;
esac
