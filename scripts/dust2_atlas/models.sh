#!/usr/bin/env bash
set -eu
source scripts/dust2_atlas/env.sh
export MOTION_ROOT=$B/$1
mode=$2
shift 2
for method in "$@"; do
    case "$method" in
      map*) python_bin="$U/map-anything/.venv/bin/python" ;;
      vggt) python_bin=$V ;;
      *) python_bin=$G ;;
    esac
    log="$MOTION_ROOT/$method-$mode.log"
    "$python_bin" -u "$T/infer.py" "$method" "$mode" >"$log" 2>&1 || { tail -10 "$log"; exit 1; }
done
