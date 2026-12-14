#!/usr/bin/env bash
# Одинаковые кандидаты, общий граф адресов, без разметки и границ эпизодов.
set -euo pipefail
source scripts/relay/env.sh
"$C" - <<'PY'
import cv2
from transport_run import run,scenario,inputs
from variants import CONFIG
cv2.setNumThreads(1)
env=scenario("blind")
data=inputs("blind")
for k in ["fresh","full","fresh1","fresh_veto"]:
    run("blind",env,data,variant=k,**CONFIG[k])
run("blind_12",env,inputs("blind_12"),model="unary",variant="direct12",mode="fresh")
PY
