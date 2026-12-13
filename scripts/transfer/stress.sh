#!/usr/bin/env bash
set -euo pipefail
source scripts/transfer/env.sh
for s in office apartment_0 apartment_2;do
    "$C" "$Q/streams.py" plan "$s" stress
    "$P" "$Q/streams.py" capture "$s" stress
    "$C" "$Q/vision.py" keys "stress/$s"
done
PYTHONPATH="$W/lib:$PYTHONPATH" "$G" "$Q/vision.py" images stress/{office,apartment_0,apartment_2}
bash "$Q/test_map.sh" metric stress
"$ML" "$Q/adapt.py" stress
"$C" "$Q/guard.py" stress
"$C" "$Q/evaluate_transfer.py" metric stress
