#!/usr/bin/env bash
set -euo pipefail
source scripts/relay/env.sh
"$C" "$X/bridge.py" "$1"
"$G" "$X/decide.py" both "room-$1"
"$C" "$X/room_score.py" "$1"
