#!/usr/bin/env bash
# Флаг снимка в 0.32.2 иногда завершает просмотрщик с ошибкой уже после записи PNG.
set -euo pipefail
source scripts/studio/env.sh
key=$1
tab=$2
path="$V/$key/profiles/base"
"$R/python" "$I/exhibit.py" "$key" --tab "$tab" --limit 36
file="$V/$key-$tab.png"
"$R/rerun" --screenshot-to "$file" --window-size 1280x820 "$path/preview.rrd" >"$V/$key-$tab.log" 2>&1 || { test -s "$file" && grep -q 'Failed to take store hub' "$V/$key-$tab.log"; }
