# First Gazebo youBot + RGB camera (ROS Noetic)

**Status:** new integration recipe; source XML is checked in GitHub CI, **not yet verified on the owner's GPU / real robot**. This file does not install or start anything remotely. Run on the owner's Ubuntu machine.

This implementation belongs to `robot/ros1/uirs_youbot_sim/`, **not** the `uirs/methods` library. It reuses the unmodified third-party youBot robot geometry and base controllers, adds an adjustable RGB camera, and a simple room with colored landmarks.

## 1. Existing environment

On Ubuntu host (not in Distrobox): first inspect `git status --short`. This ROS package is currently in the **feature branch / PR #2**, not in `main`:

```bash
cd ~/workbench/visual-localization
git status --short
git fetch origin
git switch --track origin/feat/gazebo-youbot-camera-mvp
# If this local branch already exists: git switch feat/gazebo-youbot-camera-mvp
```

Do not discard uncommitted work; if the checkout would overwrite it, stop and preserve your changes first.

Enter the existing ROS Noetic container:

```bash
distrobox enter ros1-nvidia
source /opt/ros/noetic/setup.bash
gazebo --version  # already installed: 11.15.1
```

**Close any previous standalone Gazebo** before launching via ROS, because it can already occupy the Gazebo master port.

## 2. Fetch third-party packages and link our ROS package

The renamed upstream repositories are `a2s-institute/youbot_description` (branch `kinetic-devel`) and `a2s-institute/youbot_simulation` (branch `noetic-devel`). The latter has a `steered_wheel_base_controller` subscribed to absolute `/cmd_vel`, and publishes absolute `/odom`. They are **not** our robot hardware EtherCAT driver.

```bash
mkdir -p ~/youbot_sim_ws/src
cd ~/youbot_sim_ws/src

# Only run these clone commands if those paths do not already exist.
git clone -b kinetic-devel https://github.com/a2s-institute/youbot_description.git
git clone -b noetic-devel https://github.com/a2s-institute/youbot_simulation.git

ln -s ~/workbench/visual-localization/robot/ros1/uirs_youbot_sim uirs_youbot_sim
```

If `youbot_description`, `youbot_simulation`, or `uirs_youbot_sim` already exist, inspect them rather than overwrite/clone again. Do not put another `youbot_description` with the same package name in this workspace.

```bash
sudo apt update
sudo apt install -y \
  python3-catkin-tools \
  ros-noetic-gazebo-ros-pkgs ros-noetic-gazebo-ros-control \
  ros-noetic-ros-control ros-noetic-ros-controllers \
  ros-noetic-robot-state-publisher ros-noetic-xacro \
  ros-noetic-angles ros-noetic-control-toolbox \
  ros-noetic-kdl-parser ros-noetic-realtime-tools \
  ros-noetic-roslint ros-noetic-controller-interface

cd ~/youbot_sim_ws
catkin_make -DCATKIN_ENABLE_TESTING=OFF
source devel/setup.bash
rospack find youbot_description
rospack find youbot_gazebo_control
rospack find uirs_youbot_sim
```

If `catkin_make` fails, fix the actual build error before proceeding. Do not guess that a controller is running merely because the model can spawn.

## 3. Launch Gazebo and the robot

**Terminal 1 (Distrobox, with sourced ROS and workspace)**:

```bash
roslaunch uirs_youbot_sim first_room.launch
```

This launch file starts `gzserver`, loads a small room, expands our `youbot_with_camera.urdf.xacro` (which includes the upstream youBot), spawns the robot, starts controllers, and sets a 0.5 s command watchdog (the upstream default yaml disables it).

**Terminal 2 (Distrobox, NVIDIA PRIME enabled)**:

```bash
__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia gzclient
```

The user's `gazebo-nvidia` alias launches a **new** `gazebo`, not the client of our running ROS simulation. Use `gzclient` as shown, or start the ROS launch with `gui:=true` and PRIME environment variables.

## 4. Verify ROS before moving

**Terminal 3 (inside Distrobox, source the workspace)**:

```bash
source /opt/ros/noetic/setup.bash
source ~/youbot_sim_ws/devel/setup.bash
rosservice call /controller_manager/list_controllers "{}"
rostopic info /cmd_vel
rostopic echo -n 1 /odom
rostopic list | grep -E 'uirs/front_camera|cmd_vel|odom'
rostopic hz /uirs/front_camera/image_raw
rostopic echo -n 1 /uirs/front_camera/camera_info
```

Expect a running `base_controller`, a subscriber on `/cmd_vel`, `/odom` messages and approximately 10 Hz camera images. Exact performance depends on simulation speed. If those don't appear, stop and inspect ROS/Gazebo logs.

To see what the camera sees:

```bash
sudo apt install -y ros-noetic-image-view
rosrun image_view image_view image:=/uirs/front_camera/image_raw
```

## 5. Safe two-second test

**Only after the simulation controller is confirmed:**

```bash
rosrun uirs_youbot_sim move_forward.py --seconds 2 --speed 0.2
```

The script refuses to run without the Gazebo model-state service, waits for a `/cmd_vel` subscriber, publishes a forward command at 20 Hz, and always attempts to publish repeated zero-velocity commands. The controller has an additional 0.5 s timeout. Do not use this script to drive a real robot.

Before / after, inspect Gazebo ground truth:
```bash
rosservice call /gazebo/get_model_state "{model_name: youbot, relative_entity_name: world}"
```
Distance may be less than 0.4 m due to acceleration, physical interaction, or simulation timing; never report 0.4 m as a measured result.

## 6. Change camera position or angle

The camera is mounted on `base_link`. Default position `xyz=(0.24,0,0.30)` meters and pitch `-0.10` radians (illustrative; **not physical youBot camera calibration**). Example:

```bash
roslaunch uirs_youbot_sim first_room.launch camera_x:=0.20 camera_z:=0.42 camera_pitch:=-0.25
```

One experiment corresponds to a fixed mount. Dynamic panning later requires a joint and joint-state/TF handling. The Gazebo camera currently publishes 640x480 RGB at 10 Hz through `libgazebo_ros_camera.so`.

## 7. Recording plan (after verifying topics)

Use separate recordings for inputs and evaluation truth, to avoid leaking Gazebo's true pose into the localization algorithm:

```bash
mkdir -p ~/workbench/uirs-recordings/first_room_001
cd ~/workbench/uirs-recordings/first_room_001

# Terminal for inputs:
rosbag record -O observations.bag \
  /uirs/front_camera/image_raw /uirs/front_camera/camera_info /odom /tf /tf_static

# Another terminal for evaluation only:
rosbag record -O ground_truth.bag /gazebo/model_states
```

Start both records, drive, stop each with Ctrl+C. `rosbag` handles independent timestamped streams. Later, store camera mount, world version, map version and reference/test split in a manifest. The Gazebo `/gazebo/model_states` stream is **for evaluation only**.

## What is still missing?

- This is **a first camera/robot integration**, not a measured end-to-end youBot run.
- Not yet a multi-room known map; geometry of the first room is only a visual test scene.
- No actual data recording, dataset exporter, or VPR model attached yet.
- Simulated Gazebo base is not guaranteed to reproduce real mecanum-wheel motion exactly.
- Preserve current EXP001–EXP020 and `uirs/topology.py`; later a recording adapter will feed workflows.

## Expected local run checklist

1. `catkin_make` successful.
2. Gazebo shows youBot and the cabinet/table.
3. `base_controller` running; `/odom` available.
4. RGB camera image and camera_info topics available.
5. Forward command for 1–2 seconds, then stop.
6. First two independent rosbag streams recorded.

See `docs/ARCHITECTURE_VISION.md` and `docs/PLACE_REPRESENTATIONS.md` for how the camera and its observations connect to the research methods.
