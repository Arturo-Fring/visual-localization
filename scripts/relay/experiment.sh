#!/usr/bin/env bash
# Одинаковая обработка натуральных и диагностических последовательностей из кэша признаков.
set -euo pipefail
source scripts/relay/env.sh
for name in "$@"; do
    if [[ ! -s "$Y/seq_$name.npz" ]];then "$C" "$X/track.py" "$name";fi
    "$C" "$X/relations.py" "$name"
    "$G" "$X/decide.py" both "$name"
    "$C" "$X/metrics.py" both "$name"
done
