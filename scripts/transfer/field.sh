#!/usr/bin/env bash
set -euo pipefail
source scripts/transfer/env.sh
v=$1
for s in office apartment_0;do
    "$C" "$Q/mapping.py" "$v" "$s" features
    "$ML" "$Q/predict.py" "$v" "$s"
    "$C" "$Q/mapping.py" "$v" "$s" actions
done
