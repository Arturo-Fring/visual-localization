#!/usr/bin/env bash
# Run only INSIDE ROS Noetic Distrobox. Does NOT touch existing simulator assets.
set -euo pipefail

UPSTREAM_URL="https://github.com/aws-robotics/aws-robomaker-small-house-world.git"
UPSTREAM_REF="ros1"
UPSTREAM_SHA="dd44be6205b2e6577bf641300dacc1699cb2ca81"
WS="${UIRS_ROS_WS:-$HOME/youbot_sim_ws}"
PKG="$WS/src/aws-robomaker-small-house-world"
TOOL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

if [[ ! -f /opt/ros/noetic/setup.bash ]]; then
  echo "ERROR: Run inside the ros1-nvidia Distrobox with /opt/ros/noetic." >&2
  exit 2
fi
for command in git python3 catkin_make; do
  if ! command -v "$command" >/dev/null 2>&1; then
    echo "ERROR: required command missing: $command" >&2
    exit 2
  fi
done

mkdir -p "$WS/src"
if [[ -e "$PKG" ]]; then
  if [[ ! -d "$PKG/.git" ]]; then
    echo "ERROR: $PKG already exists but is not a Git checkout." >&2
    exit 2
  fi
  echo "Upstream house repository already exists: $PKG"
else
  echo "Downloading AWS Small House World into ROS workspace (not UIRS Git repo)..."
  git clone --depth 1 --single-branch --branch "$UPSTREAM_REF" "$UPSTREAM_URL" "$PKG"
fi

actual_sha="$(git -C "$PKG" rev-parse HEAD)"
if [[ "$actual_sha" != "$UPSTREAM_SHA" ]]; then
  echo "ERROR: Upstream checkout revision mismatch." >&2
  echo "Expected: $UPSTREAM_SHA" >&2
  echo "Found:    $actual_sha" >&2
  echo "Keeping the checkout untouched; pin update requires explicit review." >&2
  exit 3
fi

python3 "$TOOL_DIR/check_small_house_assets.py" --root "$PKG"
source /opt/ros/noetic/setup.bash
echo "Building catkin workspace with the new optional world ROS package..."
cd "$WS"
catkin_make -j2 -DPYTHON_EXECUTABLE=/usr/bin/python3 -DCATKIN_ENABLE_TESTING=OFF
echo
echo "READY: installation checked, no existing UIRS simulation files overwritten."
echo "In each NEW ROS terminal run:"
echo "  source $TOOL_DIR/small_house_env.sh"
echo "Then launch Gazebo:"
echo "  roslaunch uirs_youbot_sim small_house_mecanum.launch friction_mode:=rollers"
