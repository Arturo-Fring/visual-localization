#!/usr/bin/env bash
# Контроль влияния пустых дескрипторов. В Office оставляем одну и ту же карту.
set -euo pipefail
source scripts/transfer/env.sh
s=apartment_0
export MOTION_ROOT="$D/atlas/$s"
if [[ ! -s "$MOTION_ROOT/finite/sparse.npz" ]]; then
    "$G" "$S/pairs.py" finite 2 18
    "$C" "$S/map_sfm.py" finite
    "$C" "$S/export.py" finite
fi
unset MOTION_ROOT
for layer in atlas topology field; do
    mkdir -p "$D/finite/$layer"
    if [[ ! -e "$D/finite/$layer/office" ]]; then
        cp -a "$D/metric/$layer/office" "$D/finite/$layer/office"
    fi
done
"$C" "$Q/mapping.py" finite "$s" geometry
"$C" "$Q/mapping.py" finite "$s" features
"$ML" "$Q/predict.py" finite "$s"
"$C" "$Q/mapping.py" finite "$s" actions
"$P" "$Q/revisit.py" finite "$s" render
"$G" "$Q/revisit.py" finite "$s" register
"$C" "$Q/revisit.py" finite "$s" expand
bash "$Q/test_map.sh" finite dev test
