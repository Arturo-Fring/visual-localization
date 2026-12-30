#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
export RERUN_ANALYTICS_ENABLED=false
s=scripts/d435
p=.lab/d435
mkdir -p "$p"
"$s/run" audit.py >"$p/audit2.log"
"$s/run" inspect_data.py >"$p/inspect.log"
"$s/run" check.py
"$s/gpu" compare.py >"$p/compare2.log" 2>&1
"$s/gpu" pairs.py lab1 lab2 head body >"$p/pairs.log"
"$s/run" edges.py lab1 lab2 head body >"$p/edge.log"
"$s/solve" --initial lab1 lab2 >"$p/first.log"
"$s/solve" head body >>"$p/first.log"
"$s/run" flow.py >"$p/flow.log"
"$s/solve" lab1 lab2 >"$p/final.log"
"$s/adjust" >"$p/ba.log"
"$s/gpu" hybrid.py >"$p/hybrid.log"
"$s/run" metrics.py >"$p/metrics.log"
"$s/run" fuse.py lab1 lab2 >"$p/fuse.log"
"$s/run" support.py >"$p/support.log"
"$s/gpu" query.py >"$p/query.log"
"$s/run" heldout.py >"$p/hold.log"
"$s/run" edges.py head_masked body_masked >"$p/masked.log"
"$s/solve" head_masked body_masked >>"$p/masked.log"
"$s/run" person.py >"$p/person.log"
"$s/run" shapes.py
"$s/run" export_person.py >"$p/export.log"
"$s/run" diagnostics.py >"$p/detail.log"
"$s/run" review.py >"$p/review.log"
for n in stereo lab1 lab2 head body; do "$s/run" view.py "$n"; done
"$s/run" verify.py
.lab/envs/rerun/bin/rerun rrd verify "$p"/*.rrd | tee "$p/verify.log"
