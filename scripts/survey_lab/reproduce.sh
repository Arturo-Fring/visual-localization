#!/usr/bin/env bash
# Full replay on a prepared project checkout. See README for inputs and storage.
set -euo pipefail
source scripts/survey_lab/env.sh
main=apartment_0/full
chess=chess/submaps
office=office/submaps
room=1_room/submaps
walk=3_walking_xyz/submaps
sit=3_sitting_xyz/submaps

"$C" "$Z/build.py" apartment_0/{full,partial,thin,variable,fixed,schedule,no_turn,mono,ffs,sgbm} \
    office/{full,submaps} chess/{submaps,thin} 1_desk/full 1_desk2/submaps "$room" \
    3_{walking,sitting}_xyz/{submaps,masked}
"$C" "$Z/localize.py" \
    "$main"/base/fast/live/flow/black/jump/outage/foreign/sift/stable/stress/compact/sparse/hybrid/virtual/budget \
    apartment_0/{partial,variable,fixed,schedule,no_turn,mono,ffs,sgbm}/base apartment_0/thin/base/extra \
    "$chess"/base/fast/live/flow/black/jump/sift/stable/stress/compact/sparse/hybrid/virtual/budget chess/thin/base/extra \
    "$office"/base/fast/flow/compact/stable office/full/base \
    1_desk/full/base/fast/sift/sparse/hybrid/stress 1_desk2/submaps/base/fast/stress \
    "$room"/base/fast/flow/stable/stress "$walk"/base/fast/flow/semantic/stable/stress \
    "$sit"/base/flow/semantic/stable/stress 3_{walking,sitting}_xyz/masked/semantic
"$C" "$Z/holdout.py" plan
"$P" "$Z/holdout.py" render
"$C" "$Z/localize.py" "$office"/new/door/chair
bash "$Z/score.sh"
bash "$Z/benchmark.sh"
"$C" "$Z/synthesis.py" "$main" "$chess" "$room"
"$C" "$Z/refine_query.py" "$main" apartment_0/partial "$chess" "$room" "$walk" "$office"
"$C" "$Z/conflicts.py" "$main" "$chess" "$room" "$walk" "$office"
for tool in audit spectral changes replay fallback transfer_check;do "$C" "$Z/$tool.py";done
cp "$E/transfer.json" docs/lab_evidence/survey_lab/room-transfer.json
"$C" "$Z/independent.py"
bash "$Z/run.sh" geometry
for tool in places_eval checks evidence;do "$C" "$Z/$tool.py";done
bash "$Z/run.sh" record-all
bash "$Z/run.sh" check
