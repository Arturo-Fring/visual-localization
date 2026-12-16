#!/usr/bin/env bash
set -eu
source scripts/survey_lab/env.sh
for name in apartment_0/full chess/submaps 1_room/submaps office/submaps; do
    "$C" "$Z/deploy.py" "$name/pack"
    for mode in always four online;do
        "$C" "$Z/deploy.py" "$name/$mode"
        "$C" "$Z/evaluate.py" "$name/$mode"
    done
done
