#!/usr/bin/env bash
set -euo pipefail
source scripts/transfer/env.sh
"$C" "$Q/frontier.py"
"$P" "$Q/streams.py" capture office frontier
"$C" "$Q/vision.py" keys frontier/office
PYTHONPATH="$W/lib:$PYTHONPATH" "$G" "$Q/vision.py" images frontier/office
bash "$Q/test_map.sh" finite frontier
"$ML" "$Q/adapt.py" frontier finite
"$C" "$Q/guard.py" frontier finite
"$C" "$Q/evaluate_transfer.py" finite frontier
