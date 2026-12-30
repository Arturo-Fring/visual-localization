#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
umask 077
source scripts/dust2_atlas/env.sh
unset C
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
export C=${D435_SOURCE:-$HOME/workbench/camera-test}
for m in "$@"; do
 case "$m" in
 vggt) py=$V ;;
 mapk) py=$U/map-anything/.venv/bin/python ;;
 mast) py=$U/mast3r/.venv/bin/python ;;
 *) py=$G ;;
 esac
 "$py" -u scripts/d435/predict.py "$m" >".lab/d435/v2/$m.log" 2>&1 || { tail -c 900 ".lab/d435/v2/$m.log"; exit 1; }
done
