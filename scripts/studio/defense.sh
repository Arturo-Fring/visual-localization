#!/usr/bin/env bash
# Один набор эпизодов для демонстрации, чтения RRD и экспорта снимков.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/relay/env.sh
scenes=(survey surface points edges floor places success ambiguity flow reject track address route failure review layers)
episode() {
    case "$1" in
        survey|surface|points|edges|floor|places) key=replica; tab=$1; start=0; count=1 ;;
        success) key=office; tab=live; start=0; count=40 ;;
        ambiguity) key=office; tab=match; start=1552; count=16 ;;
        flow) key=office; tab=flow; start=1552; count=24 ;;
        reject) key=office; tab=match; start=891; count=24 ;;
        track) key=office; tab=track; start=1555; count=16 ;;
        address) key=replica; tab=address; start=0; count=96 ;;
        route) key=office; tab=route; start=0; count=1 ;;
        failure) key=replica; tab=route; start=0; count=1 ;;
        review) key=replica; tab=review; start=0; count=1 ;;
        layers) key=replica; tab=layers; start=0; count=32 ;;
        *) echo "Эпизоды: ${scenes[*]} | office replica dust" >&2; exit 2 ;;
    esac
    stem=demo-$tab-$start
    file="$V/$key/$stem.rrd"
}
run() {
    episode "$1"
    if [[ "$2" == build || ! -s "$file" || ( -s "$file.frames" && "$(<"$file.frames")" != "$count" ) ||
          "$X/defense_view.py" -nt "$file" ||
          "$X/defense_layers.py" -nt "$file" || "$I/route_review.py" -nt "$file" ||
          "$V/$key/fresh.jsonl.gz" -nt "$file" ]]; then
        bash "$X/run.sh" defense-build "$key" "$tab" "$start" "$count"
    fi
    case "$2" in
        check|build)
            "$R/rerun" rrd verify "$file"
            "$R/python" "$X/defense_view.py" clip "$key" "$tab" "$start" "$count"
            printf '%s\n' "$count" >"$file.frames" ;;
        open) exec "$R/rerun" "$file" ;;
        shot)
            if [[ -x "$V/visual/usr/bin/Xvfb" ]]; then export XVFB=${XVFB:-$V/visual/usr/bin/Xvfb}; fi
            export STUDIO_SIZE=${STUDIO_SIZE:-1650x990}
            if [[ "$tab" == survey ]]; then export RENDER_WAIT=${RENDER_WAIT:-16}; fi
            bash "$I/screenshot.sh" "$key" "$stem" ;;
    esac
}
case "${1:-list}" in
    list) printf '%s\n' "${scenes[@]}" office replica dust ;;
    office|replica) exec bash "$X/run.sh" defense "$1" ;;
    dust) exec bash scripts/regression/run.sh field ;;
    desk) exec bash "$I/run.sh" desk "${2:-replica}" --q0 "${@:3}" ;;
    setup) bash "$X/run.sh" weights; "$C" "$X/defense.py" test ;;
    build|check|shot)
        mode=$1
        shift
        if [[ $# == 0 ]]; then set -- "${scenes[@]}"; fi
        for scene in "$@"; do run "$scene" "$mode"; done ;;
    verify)
        bash "$X/run.sh" defense-check
        "$C" "$I/route_review.py" | diff -u docs/lab_evidence/relay/route_review.json -
        "$R/rerun" rrd verify .lab/survey_lab/joint/wheel/wheel-survey.rrd
        for scene in "${scenes[@]}"; do run "$scene" check; done ;;
    *) run "$1" open ;;
esac
