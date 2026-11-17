# AWS RoboMaker Small House World × KUKA youBot — Gazebo Classic 11

**Purpose:** a substantially more visually informative *indoor* room/house than the minimal `first_room.world`. Includes furniture, room partitions, windows, wall art, textured meshes, etc. Intended for a new VPR / graph / odometry experiment; original EXP-021 recordings and map **are not interchangeable** with this world.

**Source:** [aws-robotics/aws-robomaker-small-house-world](https://github.com/aws-robotics/aws-robomaker-small-house-world), branch `ros1`, pinned commit `dd44be6205b2e6577bf641300dacc1699cb2ca81`. Upstream `LICENSE` contains an MIT-style license grant, while `package.xml` says `Apache 2.0`; do not silently relicense or bundle their assets in the UIRS repository. The upstream ROS1 README documents use with Gazebo Classic 7/9, **not a tested guarantee for Gazebo 11 or this youBot**. We have verified world structure/model paths, but *must validate local GPU rendering/physics after installation*.

## Architecture / isolation

- `first_room_mecanum.launch` retains its original defaults: `first_room.world`, origin pose, 48 passive Mecanum rollers. It now takes optional `world_name` and `spawn_x/y/z/yaw` parameters.
- `small_house_mecanum.launch` reuses the **same** youBot model, Askenavn Mecanum controller, ROS camera and topics, but selects AWS `small_house.world`.
- External assets remain at `~/youbot_sim_ws/src/aws-robomaker-small-house-world`, **outside the UIRS Git repo**. More than 100 MB uncompressed models/textures (plus other upstream docs/photos/maps); allow disk space and first download time.
- Pin prevents unexpectedly pulling a newer house layout when repeating a research experiment.
- **No hardware robot/EtherCAT driver is started.**

## 1. Install, ONCE inside the ROS Noetic Distrobox

In **main Ubuntu** (before entering container), from the feature branch:

```bash
cd ~/workbench/visual-localization
git pull --ff-only
df -h ~
distrobox enter ros1-nvidia
```

Inside `ros1-nvidia`:

```bash
bash ~/workbench/visual-localization/robot/ros1/uirs_youbot_sim/tools/install_small_house.sh
```

This verifies ROS Noetic, clones the exact upstream `ros1` revision into `~/youbot_sim_ws/src`, checks every referenced model has `model.sdf` and `model.config`, and builds the whole catkin workspace. Existing `first_room.world`, controllers, local ROS package and experiments are not replaced. If the upstream branch moves, install refuses the unexpected revision rather than silently changing assets.

## 2. Start Small House simulation

In a **NEW Distrobox terminal** (not the host Ubuntu), source the dedicated environment script:

```bash
source ~/workbench/visual-localization/robot/ros1/uirs_youbot_sim/tools/small_house_env.sh
roslaunch uirs_youbot_sim small_house_mecanum.launch friction_mode:=rollers
```

`small_house_env.sh` sources ROS and catkin and sets `GAZEBO_MODEL_PATH` to the pinned upstream `models/` folder. This is essential: the world alone references ~64 `model://` assets, and missing this path results in an empty/incomplete scene or errors loading textures/meshes.

Default spawn is **tentative** `x=-3.665503, y=-0.4874, z=0.15, yaw=0`. These coordinates are inspired by the upstream world source's commented robot-test ball location; **they have NOT been validated for the wider youBot with passive rollers**. Before movement, confirm the robot is not in a wall/furniture and does not tip/fall. To try a different start location (after visually inspecting the scene):

```bash
roslaunch uirs_youbot_sim small_house_mecanum.launch \
  friction_mode:=rollers spawn_x:=-3.7 spawn_y:=-0.5 spawn_yaw:=0
```

Do not start two `roslaunch` instances at once; fully stop the current launch before changing spawn.

## 3. GUI and RGB viewing

In a **second new Distrobox terminal** (source again!):

```bash
source ~/workbench/visual-localization/robot/ros1/uirs_youbot_sim/tools/small_house_env.sh
__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia gzclient
```

In a **third new Distrobox terminal**:

```bash
source ~/workbench/visual-localization/robot/ros1/uirs_youbot_sim/tools/small_house_env.sh
rosrun image_view image_view image:=/uirs/front_camera/image_raw
```

The **correct** image topic is `/uirs/front_camera/image_raw`. Watch `rostopic hz /uirs/front_camera/image_raw` or `rostopic echo -n 1 /uirs/front_camera/camera_info` if the window is empty. Use separate ROS terminals for teleop and bag recording, just as before; they only need the normal ROS setup, but sourcing `small_house_env.sh` is convenient and consistent.

## 4. Acceptance / first camera test

No permanent topological map is invented for this unfamiliar house. Start with **no movement**. Inspect the robot in gzclient, confirm the walls/furniture render (not an empty plane), then from a ROS shell:

```bash
rostopic list | grep -E '^/odom$|^/uirs/front_camera/(image_raw|camera_info)$'
rostopic hz /uirs/front_camera/image_raw
rosservice call /gazebo/get_model_state "{model_name: 'youbot', relative_entity_name: 'world'}"
```

If `gzclient` or the camera shows missing meshes / blank textures, inspect `GAZEBO_MODEL_PATH` **in both terminals**. Avoid testing forward drive until the spawn location is verified to have physical clearance. Keep GUI closed when checking CPU/GPU load: a furnished house plus 48 passive rollers is heavier than `first_room.world`; Gazebo may run much slower than real time.

Once visuals, collision clearance, wheel controller, RGB and `/odom` are confirmed locally, record pilot run `house_ref_001` with `record_session.py` and export via `export_session.py`. *Do not use* `examples/gazebo_room_v1/map.json` for this new room. The proper next step is to record reference trajectories and author new nodes from the actual room layout and image observations **before** analyzing independent test data.

For simple smoke tests without launching Gazebo:

```bash
python3 ~/workbench/visual-localization/robot/ros1/uirs_youbot_sim/tools/check_small_house_assets.py \
  --root ~/youbot_sim_ws/src/aws-robomaker-small-house-world
```

## Limits / versioning

- The existing CI only checks launch XML and setup script contracts; a **full GPU simulation run of AWS Small House is not yet verified on CI**.
- ROS Noetic / Gazebo Classic 11 are end-of-life; we retain them here because they match the already tested youBot and Askenavn controller. Future migration is independent.
- The vendor's original scene has 89 static model placements, including some fine decorative furniture; collision/visual accuracy and safe routes require testing. Do not equate successful spawn with traversal verification.

## EXP-022 — обследовательская запись AWS Small House

Для новой сцены **не использовать карту EXP-021**. После записи `house_survey_001` и экспорта из ROS-контейнера можно построить панораму обзора без создания необоснованных узлов:

```bash
cd ~/workbench/visual-localization
.venv/bin/python scripts/exp022_survey_house.py \
  --session data/recordings/house_survey_001 \
  --output results/exp022_small_house/house_survey_001
xdg-open results/exp022_small_house/house_survey_001/house_overview.png
xdg-open results/exp022_small_house/house_survey_001/trajectory_zoom.png
xdg-open results/exp022_small_house/house_survey_001/camera_contact_sheet.png
```

`house_overview.png`: траектория обследования на фоне **точек начала координат моделей SDF, а не точной карты препятствий**.
`trajectory_zoom.png`: увеличенная реальная траектория.
`camera_contact_sheet.png`: 16 кадров камеры с координатами и временем, номера совпадают с отметками на графиках.
`sampled_frames.csv`: сопоставленные кадры для последующей ручной разметки.
`survey_summary.json`: диапазоны X/Y, длина пути GT, число кадров и синхронизация.

Обследовательский GT применяется **только** для изготовления известной карты, никогда для работы локализатора. Новый дом не имеет подтверждённой топологической карты, поэтому инструмент намеренно **не придумывает 4–6 зон и рёбер**. Области/переходы выбираются после просмотра графиков и кадра камеры с учётом реальной геометрии и проезжаемости. При недостаточном покрытии сделать следующий `house_survey_002`, а не подгонять карту под тестовые данные. Для DINOv2/ORB сравнения впоследствии записываются независимые `house_ref_*` и `house_test_*`.
