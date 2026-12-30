#!/usr/bin/env bash
# Команды из корня проекта на ноутбуке, вход на робота через общий SSH-сокет.
set -eo pipefail
cd "$(dirname "$0")/../.."
source scripts/youbot/robot-shell.bash
file=scripts/youbot/camera/stream.py
box=${YOUBOT_BOX:-ros1-nvidia}
local_ros() {
    distrobox enter "$box" -- bash -ec 'source configs/youbot/ros-env.bash laptop; exec "$@"' bash "$@"
}
remote_camera() {
    local options
    local tty_opt=()
    if [[ -t 0 ]]; then tty_opt=(-t); fi
    printf -v options '%q ' "$@"
    robot "python3 - $options <<'PYTHON'
$(cat "$file")
PYTHON" "${tty_opt[@]}"
}
case "${1-}" in
    start) shift; remote_camera publish "$@" ;;
    formats) robot "python3 - <<'PYTHON'
$(cat scripts/youbot/camera/formats.py)
PYTHON" ;;
    view)
        viewer=(rosrun image_view image_view "__name:=youbot_view_$$" _filename_format:=/dev/null/frame%04i.jpg)
        case "${2-jpeg}" in
        jpeg) local_ros "${viewer[@]}" image:=/d435_test/color _image_transport:=compressed ;;
        raw) local_ros "${viewer[@]}" image:=/d435_test/color/image_raw ;;
        *) exit 2 ;;
    esac ;;
    status) local_ros timeout 8 rosnode list; local_ros timeout 8 rostopic list -v ;;
    measure)
        shift
        name=${1:?Укажите режим}
        shift
        seconds=${SECONDS_PER_MODE:-25}
        [[ "$seconds" =~ ^[1-9][0-9]*$ ]] || { echo "Нужна длительность в целых секундах" >&2; exit 2; }
        dir=${OUTPUT_DIR:-$(mktemp -d)}
        mkdir -p "$dir"
        case "$name" in
            baseline) role=baseline; params=() ;;
            jpeg5) role=publish; params=(--fps 5) ;;
            jpeg10) role=publish; params=(--fps 10) ;;
            max) role=publish; params=(--capture 30 --fps 0) ;;
            small) role=publish; params=(--fps 5 --out-width 320 --out-height 240) ;;
            raw5) role=publish; params=(--fps 5 --mode raw) ;;
            *) exit 2 ;;
        esac
        if [[ -e "$dir/$name.json" ]]; then
            echo "Результат существует. Задайте новый OUTPUT_DIR." >&2
            exit 1
        fi
        echo "$dir/$name.json"
        ssh -o BatchMode=yes kuka 'test "$(hostname)" = youbot-PC3 && test -c /dev/video4 && command -v fuser >/dev/null && ! fuser /dev/video4' || { echo "Проверьте доступность /dev/video4" >&2; exit 1; }
        test "$(local_ros timeout 8 rosnode list)" = /rosout || { echo 'Оставьте только /rosout' >&2; exit 1; }
        if [[ "$role" = baseline ]]; then
            python3 "$file" baseline --seconds "$seconds" --interface enp4s0 > "$dir/$name.host" &
        else
            local_ros python3 "$file" receive --seconds "$seconds" --interface enp4s0 "${params[@]}" > "$dir/$name.host" &
        fi
        receiver=$!
        # Дождаться завершения своего подписчика и при ошибке запуска камеры.
        result=0
        remote_camera "$role" --seconds "$seconds" "${params[@]}" > "$dir/$name.robot" || result=$?
        wait "$receiver" || result=$?
        if (( result )); then exit "$result"; fi
        python3 - "$dir/$name" <<'PYTHON'
import json
import sys
from pathlib import Path
base = sys.argv[1]
def load(suffix):
    lines = Path(base + suffix).read_text().splitlines()
    return json.loads(next(s[8:] for s in lines if s.startswith('MEASURE ')))
a, b = load('.robot'), load('.host')
if 'capture' in a:
    data = {**a, **b}
    print([(k, data[k]['count'], round(data[k]['fps'], 2)) for k in ('capture','publish','receive')])
else:
    data = dict(robot=a, host=b)
print(data['robot'])
Path(base+'.json').write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')
PYTHON
        ;;
    *) echo 'camera.sh start [параметры] | view [jpeg|raw] | status | formats | measure baseline|jpeg5|jpeg10|max|small|raw5' >&2; exit 2 ;;
esac
