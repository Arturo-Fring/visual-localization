#!/usr/bin/env bash
# Вычисление с неизменными банками. Метки test здесь никогда не открываются.
set -euo pipefail
source scripts/transfer/env.sh
v=$1
shift
"$G" "$Q/matching.py" "$v" "$@"
"$C" "$Q/hierarchical.py" "$v" "$@"
"$C" "$Q/replay.py" "$v" "$@"
