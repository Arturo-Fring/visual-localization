#!/usr/bin/env bash
# Снимок собственных данных на отдельном виртуальном дисплее после загрузки.
set -euo pipefail
source scripts/studio/env.sh
key=$1
tab=$2
path="$V/$key/profiles/base"
if [[ "$tab" == demo-* ]]; then
    recording="$V/$key/$tab.rrd"
    test -s "$recording"
elif [[ "$key" == wheel ]]; then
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
size=${STUDIO_SIZE:-1500x950}
"$xvfb" -displayfd 3 -screen 0 "${size}x24" -nolisten tcp 3>"$display_file" &
server=$!
trap 'if [[ -n "${viewer:-}" ]];then kill "$viewer" 2>/dev/null || true;fi; kill "$server" 2>/dev/null || true; rm -f "$display_file"' EXIT
for i in {1..50};do test -s "$display_file" && break;sleep .1;done
test -s "$display_file"
export DISPLAY=:$(cat "$display_file")
"$R/../lib/python3.12/site-packages/rerun_sdk/rerun_cli/rerun" --window-size "$size" "$recording" >"$V/$key-$tab.log" 2>&1 &
viewer=$!
sleep "${RENDER_WAIT:-7}"
# Увести мышь с модели в собственном Xvfb, иначе карточка текстуры закрывает карту.
"$R/python" - <<'PYX'
import ctypes as c
x = c.CDLL("libX11.so.6")
x.XOpenDisplay.restype = c.c_void_p
display = c.c_void_p(x.XOpenDisplay(None))
assert display
x.XWarpPointer(display, 0, x.XDefaultRootWindow(display), 0, 0, 0, 0, 10, 10)
x.XSync(display,0)
x.XCloseDisplay(display)
PYX
sleep 6
kill -0 "$viewer"
"$R/python" - "$V/$key-$tab.png" <<'PY'
import ctypes as c
import os
import sys
import time
from pathlib import Path
from PIL import ImageGrab

def grab():
    return ImageGrab.grab(xdisplay=os.environ["DISPLAY"])

file=Path(sys.argv[1])
grab().save(file)
seconds=int(os.getenv("CAPTURE_SECONDS","0"))
if seconds:
    assert 1 <= seconds <= 12
    x=c.CDLL("libX11.so.6")
    xt=c.CDLL("libXtst.so.6")
    x.XOpenDisplay.restype=c.c_void_p
    d=c.c_void_p(x.XOpenDisplay(None))
    assert d
    # Внутри одноразового Xvfb единственное окно принадлежит Rerun.
    window=c.c_ulong()
    x.XGetInputFocus(d,c.byref(window),c.byref(c.c_int()))
    if window.value in (0,1):
        root=x.XDefaultRootWindow(d)
        children=c.POINTER(c.c_ulong)()
        n=c.c_uint()
        x.XQueryTree(d,root,c.byref(c.c_ulong()),c.byref(c.c_ulong()),c.byref(children),c.byref(n))
        assert n.value
        x.XSetInputFocus(d,children[n.value-1],1,0)
    key=x.XKeysymToKeycode(d,32)
    for pressed in (1,0):
        xt.XTestFakeKeyEvent(d,key,pressed,0)
    x.XSync(d,0)
    x.XCloseDisplay(d)
    start=time.monotonic()
    frames=[]
    while time.monotonic()-start<seconds:
        tick=time.monotonic()
        frames.append(grab())
        time.sleep(max(0,.125-(time.monotonic()-tick)))
    frames[0].save(file.with_suffix(".gif"),save_all=True,append_images=frames[1:],
                   duration=round(1000*seconds/len(frames)),loop=0)
PY
