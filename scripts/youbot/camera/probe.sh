#!/usr/bin/env bash
# Короткая проверка RGB-D и Y8I без SDK. Нужен уже установленный cc на роботе.
set -eo pipefail
cd "$(dirname "$0")/../../.."
source scripts/youbot/robot-shell.bash
robot 'command -v cc >/dev/null
command -v fuser >/dev/null
for i in 0 2 4; do
    base=$(readlink -f "/sys/class/video4linux/video$i/device")/..
    test "$(cat "$base/idVendor")" = 8086
    test "$(cat "$base/idProduct")" = 0b07
    if fuser "/dev/video$i" >/dev/null 2>&1; then
        echo "Занято /dev/video$i" >&2
        exit 1
    fi
done
cc -std=gnu11 -Wall -O1 -x c -o "$scratch/probe" - <<"C_SOURCE"
'"$(cat scripts/youbot/camera/probe.c)"'
C_SOURCE
failed=0
for mask in 5 2 6 7; do
    echo "mask=$mask"
    timeout 15 "$scratch/probe" "$mask" 2>&1 || { echo "failed=$?"; failed=1; }
    sleep 1
done
exit "$failed"'
