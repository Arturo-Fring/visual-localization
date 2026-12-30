# Общая часть диагностики. На робота передаётся только текст для Bash.
robot() {
    local command
    ip route get 192.168.77.2 | grep -Eq 'dev enp4s0 .*src 192\.168\.77\.1 ' || {
        echo "Проверьте маршрут через enp4s0." >&2
        return 1
    }
    command=$(cat <<'BASH'
set -eo pipefail
test "$(hostname)" = youbot-PC3
ip route get 192.168.77.1 | grep -Eq 'dev enp0s25 .*src 192\.168\.77\.2 '
scratch=$(mktemp -d)
readonly scratch
trap 'rm -rf -- "$scratch"' EXIT
trap 'exit 130' INT TERM HUP
export ROS_HOME="$scratch" ROS_LOG_DIR="$scratch/log" PYTHONDONTWRITEBYTECODE=1
set -- robot
BASH
)
    command+=$'\n'"$(cat configs/youbot/ros-env.bash)"$'\n'"$1"
    shift
    # Входная оболочка youbot3 — Bash. %q сохраняет кавычки и переводы строк.
    printf -v command '%q' "$command"
    ssh "$@" -o BatchMode=yes kuka "bash --noprofile --norc -c $command"
}
