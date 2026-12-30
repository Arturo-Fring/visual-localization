#!/usr/bin/env bash
# Выполнять на ноутбуке, когда на роботе запущен только диагностический roscore.
set -eo pipefail
cd "$(dirname "$0")/../.."
env_file=configs/youbot/ros-env.bash
box=${YOUBOT_BOX:-ros1-nvidia}
source scripts/youbot/robot-shell.bash
laptop() {
    distrobox enter "$box" -- bash --noprofile --norc -ec \
        'source "$1" laptop; bash --noprofile --norc -ec "$2"' bash "$PWD/$env_file" "$1"
}
ip route get 192.168.77.2 | grep -E 'dev enp4s0 .*src 192\.168\.77\.1 '
robot 'echo "$(hostname) ROS_IP=$ROS_IP"'
timeout 5 python3 -c 'from xmlrpc.client import ServerProxy
uri = "http://192.168.77.2:11311"
try:
    code, _, master = ServerProxy(uri).getUri("/youbot_diag/host")
except OSError as error:
    raise SystemExit(f"Нет связи с ROS Master {uri}: {error}")
print("Master:", master)
if code != 1 or master.rstrip("/") != uri:
    raise SystemExit(1)'
laptop '
nodes=$(timeout 8 rosnode list)
if [[ "$nodes" != /rosout ]]; then
    echo "Ожидается только /rosout. Обнаружено: $nodes" >&2
    exit 1
fi
timeout 8 rosnode ping -c 1 /rosout'
probe() {
    local src=$1 dst=$2 token topic pub
    token="probe_${RANDOM}_${RANDOM}"
    topic="/youbot_diag/${src}_to_${dst}_$token"
    echo "$topic"
    "$src" "timeout -s INT -k 3 12 rostopic pub -r 2 $topic std_msgs/String $token >/dev/null || test \$? = 124" &
    pub=$!
    sleep 2
    local result=0
    "$dst" "timeout -k 3 15 rostopic echo -n 1 $topic" |
        tr -d "\"'" | grep -Fx "data: $token" || result=1
    wait "$pub" || result=1
    return "$result"
}
probe robot laptop
probe laptop robot
laptop 'test "$(timeout 8 rosnode list)" = /rosout'
echo 'OK: обе строки приняты, в графе остался только /rosout.'
