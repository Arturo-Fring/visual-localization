#!/usr/bin/env bash
# До фиксации алгоритма выполняются только генерация и получение гипотез.
set -euo pipefail
source scripts/relay/env.sh
"$C" "$X/blind.py" plan
"$P" "$X/blind.py" render &
pid=$!
"$G" "$X/encode.py" blind
wait "$pid"
"$G" "$X/pairs.py" blind
for name in blind blind_12;do
    "$C" "$X/track.py" "$name"
    "$C" "$X/relations.py" "$name"
    "$G" "$X/decide.py" both "$name"
done
