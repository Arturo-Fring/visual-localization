#!/usr/bin/env bash
# Из корня research-lab. Предполагаются подготовленные карты и кэши топологии.
set -euo pipefail
source scripts/dust2_field/env.sh
stage=${1:-test}
export FIELD_ROUND=${2:-1}
sites=(court vault)
version=2
case "$FIELD_ROUND" in
  1) sites=(mid court vault); dest=$W ;;
  2) dest=$W-second ;;
  3) dest=$W-third; version=3 ;;
  4) dest=$W-stream ;;
  *) exit 2 ;;
esac
run_sites() {
    local site
    for site in "${sites[@]}"; do MOTION_ROOT=$B/$site "$@"; done
}
if [[ $FIELD_ROUND == 4 ]];then
    case "$stage" in
      plan) run_sites "$C" "$F/probes.py"; exit ;;
      observe)
        "$P" "$F/capture.py" probes "${sites[@]}"
        run_sites "$G" "$F/observe.py"
        run_sites "$G" "$F/rescue.py"; exit ;;
      record) run_sites "$R/python" "$F/view_stream.py"; for site in "${sites[@]}";do "$R/rerun" rrd verify "$dest/$site/passive.rrd";done;exit ;;
      live) run_sites "$G" "$F/live_check.py"; exit ;;
      score) run_sites "$C" "$F/stream_check.py"; exit ;;
      audit|evidence|test) ;;
      *) exit 2 ;;
    esac
fi
case "$stage" in
  plan)
    if [[ $FIELD_ROUND == 2 ]]; then "$ML" "$F/feasibility.py"
    else
        for site in mid court vault; do MOTION_ROOT=$B/$site "$C" "$F/forecast.py"; done
    fi
    run_sites "$C" "$F/probes.py" ;;
  observe)
    "$P" "$F/capture.py" probes "${sites[@]}"
    run_sites "$G" "$F/observe.py" --salad ;;
  fit)
    if [[ $FIELD_ROUND == 1 ]]; then
        "$ML" "$F/learn.py" 1
        "$ML" "$F/learn.py" 2
        PYTHONPATH="$W/lib:$PYTHONPATH" run_sites "$G" "$F/semantic.py"
        run_sites "$ML" "$F/structure.py"
    elif [[ $FIELD_ROUND == 3 ]]; then
        "$ML" "$F/learn.py" 2
        "$ML" "$F/learn.py" 3
    fi
    run_sites "$C" "$F/strategy.py" "$version" full_trees
    run_sites "$C" "$F/execute.py" ;;
  survey)
    "$P" "$F/capture.py" survey "${sites[@]}"
    run_sites "$G" "$F/register.py"
    run_sites "$C" "$F/expand.py"
    run_sites "$G" "$F/rescue.py" ;;
  audit) run_sites "$C" "$F/validation.py" ;;
  score)
    if [[ $FIELD_ROUND == 1 ]];then "$ML" "$F/calibration.py" 1 "${sites[@]}";fi
    "$ML" "$F/calibration.py" "$version" "${sites[@]}"
    run_sites "$ML" "$F/benefit.py"
    run_sites "$C" "$F/sequence.py"
    "$ML" "$F/analysis_field.py" ;;
  record)
    export RERUN_ANALYTICS_ENABLED=false XDG_CONFIG_HOME="$PWD/$W/config"
    mkdir -p "$XDG_CONFIG_HOME"
    for site in "${sites[@]}"; do
        export MOTION_ROOT=$B/$site
        "$R/python" "$F/view_field.py"
        "$R/rerun" rrd verify "$dest/$site/localizability.rrd"
        "$R/python" "$F/read_field.py"
    done ;;
  evidence) "$C" "$F/evidence_field.py" ;;
  test) "$C" "$F/test_field.py" ;;
  *) echo "Этапы plan observe fit survey audit score record evidence test" >&2; exit 2 ;;
esac
