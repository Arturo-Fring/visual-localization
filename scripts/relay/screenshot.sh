#!/usr/bin/env bash
# Проверка вида записи на отдельном виртуальном дисплее.
set -euo pipefail
source scripts/relay/env.sh
key=$1
tab=$2
export XVFB=${XVFB:-"$V/visual/usr/bin/Xvfb"}
"$R/python" "$X/show.py" "$key" "$tab" 40
unset WAYLAND_DISPLAY
export XDG_CONFIG_HOME="$PWD/$Y/snapshot-config"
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
"$R/../lib/python3.12/site-packages/rerun_sdk/rerun_cli/rerun" --window-size 1500x950 "$Y/preview-$tab.rrd" >"$Y/view$tab.log" 2>&1 &
viewer=$!
sleep "${RENDER_WAIT:-7}"
kill -0 "$viewer"
"$R/python" - "$Y/view$tab.png" <<'PY'
import os
import sys
from PIL import ImageGrab
ImageGrab.grab(xdisplay=os.environ["DISPLAY"]).save(sys.argv[1])
PY
