#!/usr/bin/env bash
# Выполнять из корня research-lab. Записи открываются без запуска экспериментов.
set -euo pipefail
source scripts/survey_lab/env.sh
export J="$Z/joint" B="$E/joint" A=scripts/regression O=.lab/regression
export PYTHONPATH="$A:$J:$PYTHONPATH"
mkdir -p "$O" docs/lab_evidence/regression
case "${1:-open}" in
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
*) echo "open | history | prepare | predict | score | record | check | all" >&2;exit 2 ;;
esac
