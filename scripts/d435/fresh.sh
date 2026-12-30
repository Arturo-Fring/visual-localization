#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
umask 077
p=.lab/d435/v2
for t in p r rp x s;do
 args=(single)
 case "$t" in
 rp|x|s) args+=(full loss) ;;
 esac
 scripts/d435/gpu fresh.py "$t" all "${args[@]}"
 scripts/d435/run evaluate.py "$p"/"${t}"_all_*.json >"$p"/"$t".log
done
for mode in even wide;do
 scripts/d435/gpu fresh.py x "$mode" single
 scripts/d435/run evaluate.py "$p"/x_"${mode}"_single.json >"$p"/"$mode".log
done
