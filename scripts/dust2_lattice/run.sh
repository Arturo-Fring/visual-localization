#!/usr/bin/env bash
# Из корня research-lab, на подготовленных Atlas, topology и field.
set -euo pipefail
source scripts/dust2_field/env.sh
J=scripts/dust2_lattice
Z=.lab/dust2/lattice
export FIELD_ROUND=1
tags=(field/court field/vault field-second/court field-second/vault field/mid newcourt newvault newmid new2court new2vault new2mid)
splits=(train dev test repeat)
case "${1:-test}" in
  test) "$C" "$J/test_lattice.py"; python3 "$J/summary.py" ;;
  plan) "$C" "$J/sim_stream.py" plan; "$C" "$J/sim_stream.py" plan --repeat ;;
  render) "$P" "$J/sim_stream.py" render; "$P" "$J/sim_stream.py" render --repeat ;;
  audit) "$C" "$J/audit.py" ;;
  extract)
    "$G" "$J/measure.py" "${tags[@]}"
    PYTHONPATH="$W/lib:$PYTHONPATH" "$G" "$J/appearance.py" "${tags[@]}"
    "$C" "$J/geometry.py" "${tags[@]}" ;;
  graph)
    for s in "${splits[@]}"; do
      "$C" "$J/sequence_graph.py" "$s"
      "$C" "$J/pack.py" "$s"
    done ;;
  fit)
    "$C" "$J/inference.py" "${splits[@]}"
    "$C" "$J/paths_model.py" "${splits[@]}"
    for s in dev test repeat; do "$ML" "$J/forest.py" "$s"; done
    "$ML" "$J/reliability.py" fit
    "$ML" "$J/reliability.py" repeat
    "$ML" "$J/export_model.py"
    "$C" "$J/control.py" estimate
    "$ML" "$J/control.py" evaluate
    for s in test repeat; do "$C" "$J/score_graph.py" "$s"; done ;;
  online) PYTHONPATH="$W/lib:$PYTHONPATH" "$G" "$J/online.py" ;;
  live)
    "$C" "$J/preview.py" > "$Z/input.jsonl"
    bash "$J/run.sh" online < "$Z/input.jsonl" > "$Z/live.tmp"
    mv "$Z/live.tmp" "$Z/live.jsonl"
    "$C" "$J/diagnose.py" ;;
  cadence) "$C" "$J/cadence.py" ;;
  record)
    for s in test repeat; do "$R/python" "$J/inspect_graph.py" "$s"; done
    bash "$J/run.sh" verify ;;
  verify)
    "$R/rerun" rrd verify "$Z/test/graph.rrd" "$Z/repeat/graph.rrd"
    "$R/python" "$J/readback.py" ;;
  show) "$R/rerun" "$Z/${2:-repeat}/graph.rrd" ;;
  all)
    for stage in plan render audit extract graph fit live cadence record; do
      bash "$J/run.sh" "$stage"
    done ;;
  *) echo 'test | plan | render | audit | extract | graph | fit | online | live | cadence | record | verify | show [repeat|test] | all' >&2; exit 2 ;;
esac
