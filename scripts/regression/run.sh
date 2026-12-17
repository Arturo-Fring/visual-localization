#!/usr/bin/env bash
# Выполнять из корня research-lab. Записи открываются без запуска экспериментов.
set -euo pipefail
source scripts/survey_lab/env.sh
export J="$Z/joint" B="$E/joint" A=scripts/regression O=.lab/regression
export PYTHONPATH="$A:$J:$PYTHONPATH"
mkdir -p "$O" docs/lab_evidence/regression
case "${1:-open}" in
real-relay)
  "$C" "$A/real_relay.py" cache cpu
  "$C" "$A/real_relay.py" predict stairs corridor chess
  "$C" "$A/real_relay.py" score ;;
field) exec "$R/rerun" "$B/wheel/wheel-survey.rrd" ;;
wheel-route) shift; exec "$C" "$J/wheel_relay.py" route "$@" ;;
wheel-guide) shift; exec "$C" "$J/wheel_relay.py" guide "$@" ;;
joint-route) shift; exec "$C" "$J/wheel_map.py" route "$@" ;;
joint-guide) shift; exec "$C" "$J/wheel_map.py" guide "$A/passive.json" "$@" ;;
field-relay)
  "$G" "$A/wheel_index.py"
  "$C" "$J/wheel_relay.py" build
  "$C" "$J/wheel_relay.py" predict
  "$C" "$J/wheel_relay.py" single
  "$C" "$J/wheel_map.py" predict "$A/passive.json" checked
  "$G" "$A/wheel_index.py" exhaustive
  "$C" "$A/wheel_compare.py"
  "$C" "$A/wheel_compare.py" legacy
  "$C" "$A/wheel_score.py" known
  "$C" "$A/wheel_score.py"
  "$C" "$A/field_geometry.py" original
  "$C" "$A/field_geometry.py" surfaces
  bash "$0" field-record ;;
field-record) "$R/python" "$A/field_view.py" ;;
field-check)
  "$C" "$A/field_score.py" check
  "$C" "$A/wheel_score.py" check
  "$R/rerun" rrd verify "$B/wheel/wheel-survey.rrd"
  "$R/python" "$A/field_view.py" check ;;
field-map)
  "$C" "$A/wheel_survey.py" plan
  "$P" "$A/wheel_survey.py" render
  "$G" "$A/wheel_survey.py" cache
  for stage in raw build review dense link physical free; do "$C" "$J/wheel_map.py" "$stage"; done
  "$C" "$J/wheel_map.py" predict "$A/passive.json"
  blender -b ../assets/dust2/dust2_layers.blend -t 3 --python-exit-code 1 --python "$A/wheel_control.py"
  "$C" "$A/field_score.py" dust
  "$C" "$A/budget.py"
  bash "$0" field-relay ;;
corridor)
  for id in 4 2; do "$C" "$A/loris.py" "$id"; done
  "$C" "$A/loris.py" root
  for name in corridor corridor2; do "$C" "$A/field_score.py" "$name"; done ;;
field-controls)
  "$C" "$A/renew.py"
  "$C" "$A/renew.py" fallback
  "$C" "$A/causal.py"
  "$C" "$A/factors.py" intervene
  "$C" "$A/confidence.py"
  "$C" "$A/confidence.py" corridor2
  "$C" "$A/confidence.py" noise ;;
passive) exec "$R/rerun" "$B/181201/passive-office.rrd" "$B/181201/wheel-levels.rrd" ;;
route|pack|live) exec "$C" "$A/sequence.py" "$@" ;;
stairs)
  (cd "$E"
   if [[ ! -f stairs.zip ]]; then
     curl -fsSL --retry 2 -C - https://download.microsoft.com/download/2/8/5/28564B23-0828-408F-8631-23B1EFF1DAC8/stairs.zip -o stairs.zip.part
     mv stairs.zip.part stairs.zip
   fi
   echo '3521a1a26acb98321918ec352f8b189d301c2e3cce2de1bf2eac424d003b3929  stairs.zip' | sha256sum -c
   unzip -nq stairs.zip 'stairs/seq-*.zip' 'stairs/*Split.txt'
   cd stairs
   for i in 01 02 03 04 05 06; do unzip -nq "seq-$i.zip" 'seq-*/frame-*'; done) ;;
sequence)
  "$C" "$J/prepare.py" plan 181201
  "$P" "$J/prepare.py" render 181201
  "$C" "$A/sequence.py" train
  "$C" "$A/sequence_score.py" fit
  "$C" "$A/sequence.py" office hold studio new
  "$C" "$A/sequence.py" stairs02 stairs01 stairs04
  "$C" "$A/sequence.py" global_ref global_query
  "$C" "$A/frequency.py"
  for name in factors levels resurvey; do "$C" "$A/$name.py"; done
  "$C" "$A/sequence_score.py" score hold studio new stairs01 stairs04 global_query {split,joined}-stairs{01,04}
  for mode in pack live; do "$C" "$A/sequence.py" "$mode"; done
  "$C" "$A/sequence_checks.py" interrupt
  bash "$0" sequence-record
  bash "$0" sequence-check ;;
sequence-record) "$R/python" "$A/sequence_view.py" ;;
sequence-check)
  "$C" "$J/check_joint.py"
  "$C" "$A/sequence_checks.py" check
  "$R/rerun" rrd verify "$B/181201/"*.rrd
  "$R/python" "$A/sequence_view.py" check ;;
open) exec "$R/rerun" "$O/rerun/audit-office.rrd" "$O/rerun/legacy-office.rrd" ;;
history) bash "$A/history.sh" ;;
prepare)
  "$C" "$A/acquire.py" plan
  "$P" "$A/acquire.py" render
  for mode in salad odd; do PYTHONPATH="$W/lib:$PYTHONPATH" "$G" "$A/acquire.py" "$mode";done ;;
predict)
  "$C" "$A/paired.py" cache run
  for name in adjust transfer_audit full_search latency;do "$C" "$A/$name.py";done ;;
score)
  for name in score transfer_score diagnostics physical_audit extra_checks trace;do "$C" "$A/$name.py";done ;;
record)
  for mode in audit legacy;do "$R/python" "$A/inspect_audit.py" "$mode";done ;;
check)
  "$C" "$A/archives.py"
  "$C" "$I/checks.py"
  "$C" "$A/extra_checks.py"
  "$R/rerun" rrd verify "$O"/rerun/*-office.rrd
  "$R/python" "$A/rrd_check.py" ;;
all)
  for stage in history prepare predict score record check;do bash "$0" "$stage";done ;;
*) echo "passive | route | stairs | sequence | sequence-record | sequence-check | open | history | prepare | predict | score | record | check | all" >&2;exit 2 ;;
esac
