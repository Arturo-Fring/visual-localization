#!/usr/bin/env bash
set -eu
source scripts/survey_lab/env.sh
jobs=()
for file in "$E"/*/{submaps,full,thin,partial,fixed,schedule,no_turn,variable,sgbm,ffs,mono,masked}/*.json; do
    case "$file" in *.metrics.json|*.scored.json|*/summary.json|*/links.json) continue;; esac
    [[ -f "$file" ]] || continue
    job=${file#"$E"/}
    jobs+=("${job%.json}")
done
"$C" "$Z/evaluate.py" "${jobs[@]}"
