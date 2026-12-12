#!/usr/bin/env bash
set -euo pipefail
function predict_motion {
    "$G" "$S/locate.py" "$@"
    "$C" "$S/evaluate.py" "$@"
}
predict_motion loops safe test test_stress fresh fresh_stress
predict_motion loops raw,mean test fresh fresh_stress
predict_motion control,dense safe test fresh fresh_stress
predict_motion temporal raw test fresh
predict_motion direct,prior,wheel safe test fresh
predict_motion pi_layer,pix_layer,depth checked test fresh fresh_stress
"$G" "$S/control_query.py"
"$C" "$S/evaluate.py" anchor base test test_stress fresh fresh_stress
