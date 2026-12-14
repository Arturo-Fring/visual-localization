#!/usr/bin/env bash
set -euo pipefail
source scripts/relay/env.sh
export RELAY_HALF=${1:-cut}
"$C" "$X/outage.py" plan
"$G" "$X/outage.py" retrieve
"$C" "$X/outage.py" track
"$G" "$X/decide.py" both "$RELAY_HALF"
"$C" "$X/outage.py" transport
"$C" "$X/outage.py" audit
