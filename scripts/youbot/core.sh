#!/usr/bin/env bash
# Один временный roscore, без Catkin и драйверов. Завершение по Ctrl+C.
set -eo pipefail
cd "$(dirname "$0")/../.."
source scripts/youbot/robot-shell.bash
robot '
listeners=$(ss -H -ltn "sport = :11311")
if [[ -n "$listeners" ]] || pgrep -x "roscore|rosmaster|youbot_control" >/dev/null; then
    echo "Порт 11311 занят или уже есть процесс ROS/youBot. Остановка проверки." >&2
    exit 1
fi
timeout --foreground -s INT -k 15 600 roscore -p 11311
' -t
