#!/usr/bin/env bash
# Снимок собственных данных на отдельном виртуальном дисплее после загрузки.
set -euo pipefail
source scripts/studio/env.sh
key=$1
tab=$2
path="$V/$key/profiles/base"
if [[ "$key" == wheel ]]; then
    path=.lab/survey_lab/joint/wheel
    source scripts/survey_lab/env.sh
    export PYTHONPATH="scripts/regression:$Z/joint:$PYTHONPATH"
    "$R/python" scripts/regression/field_view.py preview "$tab"
    recording="$path/wheel-preview.rrd"
else
    "$R/python" "$I/exhibit.py" "$key" --tab "$tab" --limit 36
    recording="$path/preview.rrd"
fi
unset WAYLAND_DISPLAY
export XDG_CONFIG_HOME="$PWD/$V/snapshot-config"
mkdir -p "$XDG_CONFIG_HOME"
export VK_DRIVER_FILES=${VK_DRIVER_FILES:-/usr/share/vulkan/icd.d/lvp_icd.json}
xvfb=${XVFB:-Xvfb}
display_file=$(mktemp)
"$xvfb" -displayfd 3 -screen 0 1500x950x24 -nolisten tcp 3>"$display_file" &
server=$!
trap 'if [[ -n "${viewer:-}" ]];then kill "$viewer" 2>/dev/null || true;fi; kill "$server" 2>/dev/null || true; rm -f "$display_file"' EXIT
for i in {1..50};do test -s "$display_file" && break;sleep .1;done
test -s "$display_file"
export DISPLAY=:$(cat "$display_file")
"$R/../lib/python3.12/site-packages/rerun_sdk/rerun_cli/rerun" --window-size 1500x950 "$recording" >"$V/$key-$tab.log" 2>&1 &
viewer=$!
sleep "${RENDER_WAIT:-7}"
# Увести мышь с модели в собственном Xvfb, иначе карточка текстуры закрывает карту.
"$R/python" - <<'PYX'
import ctypes as c
x = c.CDLL("libX11.so.6")
x.XOpenDisplay.restype = c.c_void_p
display = c.c_void_p(x.XOpenDisplay(None))
assert display
x.XWarpPointer(display, 0, x.XDefaultRootWindow(display), 0, 0, 0, 0, 6, 6)
x.XCloseDisplay(display)
PYX
sleep 6
kill -0 "$viewer"
"$R/python" - "$V/$key-$tab.png" <<'PY'
import os
import sys
from PIL import ImageGrab
ImageGrab.grab(xdisplay=os.environ["DISPLAY"]).save(sys.argv[1])
PY
