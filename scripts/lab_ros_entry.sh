#!/usr/bin/env bash
# Existing dependencies only: never rebuild or install into the shared ROS workspace.
set -e
unset VIRTUAL_ENV PYTHONHOME PYTHONPATH
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
source /opt/ros/noetic/setup.bash
source "$HOME/youbot_sim_ws/devel/setup.bash"
LAB_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ROS_HOME="$LAB_REPO/.lab/ros-home"
export GAZEBO_LOG_PATH="$LAB_REPO/.lab/gazebo-logs"
mkdir -p "$LAB_REPO/.lab/tmp/gazebo"
# Gazebo Classic RTShaderSystem reads TMP and USER (not TMPDIR).
export TMP="$LAB_REPO/.lab/tmp/gazebo"
# Put the marker in the process's initial environment, visible in /proc/environ.
LAB_ARGS=("$@")
for ((i=0; i<${#LAB_ARGS[@]}; i++)); do
  if [[ "${LAB_ARGS[i]}" == --output ]]; then
    export ROS_LOG_DIR="${LAB_ARGS[i+1]}/ros-logs"
  fi
done
LAB_RUNNER="${UIRS_LAB_RUNNER:-lab_simulation.py}"
case "$LAB_RUNNER" in lab_simulation.py|lab_house_camera.py|lab_house_route.py) ;; *) echo 'Unknown laboratory runner' >&2; exit 2;; esac
exec /usr/bin/python3 "$LAB_REPO/scripts/$LAB_RUNNER" "$@"
