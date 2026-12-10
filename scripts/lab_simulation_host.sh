#!/usr/bin/env bash
# Invoke through lab_queue.py to share the serial laboratory lock/profiler.
set -euo pipefail
LAB_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LAB_RUNNER=lab_simulation.py
if [[ "${1:-}" == --house-camera ]]; then LAB_RUNNER=lab_house_camera.py; shift; fi
if [[ "${1:-}" == --house-route ]]; then LAB_RUNNER=lab_house_route.py; shift; fi
LAB_EXECUTE=false
for arg in "$@"; do [[ "$arg" != --execute ]] || LAB_EXECUTE=true; done
if [[ "$LAB_EXECUTE" == false ]]; then
  exec python3 "$LAB_REPO/scripts/$LAB_RUNNER" "$@"
fi
: "${DISPLAY:?A working Xwayland display is required for the Gazebo camera}"
: "${XAUTHORITY:?Pass the existing user Xauthority; do not change xhost permissions}"
LAB_OUTPUT=""
LAB_ARGS=("$@")
for ((i=0; i<${#LAB_ARGS[@]}; i++)); do
  if [[ "${LAB_ARGS[i]}" == --output ]]; then LAB_OUTPUT="${LAB_ARGS[i+1]}"; fi
done
[[ "$LAB_OUTPUT" == /* ]] || { echo 'Use an absolute unique output directory' >&2; exit 2; }
mkdir -p "$(dirname "$LAB_OUTPUT")"
# Claim the marker before installing cleanup: a duplicate launch must never
# terminate a previous owner's processes. Leave the lock inode in place.
exec 9>"${LAB_OUTPUT}.lock"
flock -n 9 || { echo 'Output belongs to an active launch' >&2; exit 2; }
[[ ! -e "$LAB_OUTPUT" ]] || { echo 'Output already exists; use a new attempt' >&2; exit 2; }
cleanup_lab() {
  trap '' INT TERM
  # podman client's process group does not include container processes.
  # Explicitly clean only the unique ROS_LOG_DIR marker, including the runner.
  podman exec --user arthur-u ros1-nvidia /usr/bin/python3 \
    "$LAB_REPO/scripts/lab_simulation.py" --cleanup --output "$LAB_OUTPUT"
}
trap cleanup_lab EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
renderer=(--env __NV_PRIME_RENDER_OFFLOAD=1 --env __GLX_VENDOR_LIBRARY_NAME=nvidia)
if [[ "${UIRS_GAZEBO_RENDERER:-nvidia}" == mesa ]]; then
  renderer=(--env LIBGL_ALWAYS_SOFTWARE=1 --env __GLX_VENDOR_LIBRARY_NAME=mesa --env LP_NUM_THREADS=2)
fi
podman exec --user arthur-u --env USER=arthur-u --env LOGNAME=arthur-u \
  --env UIRS_LAB_RUNNER="$LAB_RUNNER" \
  --env DISPLAY="$DISPLAY" --env XAUTHORITY="$XAUTHORITY" \
  "${renderer[@]}" \
  ros1-nvidia timeout --signal=INT --kill-after=30 660 \
  bash "$LAB_REPO/scripts/lab_ros_entry.sh" "$@" &
wait $!
