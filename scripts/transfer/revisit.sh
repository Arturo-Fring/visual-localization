#!/usr/bin/env bash
set -euo pipefail
source scripts/transfer/env.sh
for site in office apartment_0;do
    "$P" "$Q/revisit.py" "$1" "$site" render
    "$G" "$Q/revisit.py" "$1" "$site" register
    "$C" "$Q/revisit.py" "$1" "$site" expand
done
