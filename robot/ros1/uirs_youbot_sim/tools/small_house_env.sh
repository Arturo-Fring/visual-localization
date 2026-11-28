#!/usr/bin/env bash
# Source this in EVERY Distrobox terminal used for AWS house gzserver/gzclient.
# Usage: source ~/workbench/visual-localization/robot/ros1/uirs_youbot_sim/tools/small_house_env.sh
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "ERROR: source this script; do not execute it." >&2
  exit 2
fi
unset VIRTUAL_ENV PYTHONHOME PYTHONPATH
WS="${UIRS_ROS_WS:-$HOME/youbot_sim_ws}"
HOUSE="$WS/src/aws-robomaker-small-house-world"
if [[ ! -f /opt/ros/noetic/setup.bash || ! -f "$WS/devel/setup.bash" ]]; then
  echo "ERROR: ROS Noetic/catkin workspace not configured." >&2
  return 2
fi
if [[ ! -d "$HOUSE/models" || ! -f "$HOUSE/worlds/small_house.world" ]]; then
  echo "ERROR: AWS Small House assets missing. Run tools/install_small_house.sh first." >&2
  return 2
fi
if [[ "$(git -C "$HOUSE" rev-parse HEAD 2>/dev/null)" != "dd44be6205b2e6577bf641300dacc1699cb2ca81" ]]; then
  echo "ERROR: AWS house version differs from tested pin; check checkout." >&2
  return 2
fi
source /opt/ros/noetic/setup.bash
source "$WS/devel/setup.bash"
case ":${GAZEBO_MODEL_PATH:-}:" in
  *":$HOUSE/models:"*) ;;
  *) export GAZEBO_MODEL_PATH="$HOUSE/models${GAZEBO_MODEL_PATH:+:$GAZEBO_MODEL_PATH}" ;;
esac
# Ensure models are discovered without contacting deprecated online database.
export GAZEBO_MODEL_DATABASE_URI=""
export UIRS_SMALL_HOUSE_ROOT="$HOUSE"
echo "ROS Noetic and AWS Small House models ready: $HOUSE"
