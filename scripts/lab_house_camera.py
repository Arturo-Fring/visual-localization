#!/usr/bin/env python3
"""Управляемая RGB-D съёмка готовых Gazebo-сцен без драйвера робота."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from uirs.research.lab import hash_file, stop_group, write_json, rss_for_environment
from uirs.research.free_camera import (
    CameraSettings, FreeCamera, SynchronizedImages,
    camera_sdf as render_camera_sdf, quaternion_from_rpy,
)
from uirs.geometry.camera_frames import world_from_optical
from uirs.workflows.camera_capture import save_view
from lab_simulation import (
    assert_simulation,
    cleanup_owned_processes,
    require_unused_port,
)

HOUSE = Path.home() / "youbot_sim_ws/src/aws-robomaker-small-house-world"
HOUSE_COMMIT = "dd44be6205b2e6577bf641300dacc1699cb2ca81"
MODEL = "uirs_survey_camera"


def validate_views(config: dict) -> None:
    CameraSettings.from_mapping(config)
    if not (
        64 <= config["width"] <= 640
        and 64 <= config["height"] <= 480
        and 0.3 <= config["horizontal_fov"] <= 2
    ):
        raise ValueError("Camera resolution/FOV outside bounded pilot limits")
    views = config["views"]
    ids = [v["id"] for v in views]
    if not 1 <= len(views) <= 100 or len(ids) != len(set(ids)):
        raise ValueError("Require 1..100 unique keyviews")
    xy_limit = float(config.get("camera_xy_limit_m", 15))
    height_limit = float(config.get("camera_height_limit_m", 2))
    if not (0 < xy_limit <= 100 and 0.2 < height_limit <= 30):
        raise ValueError("Invalid bounded camera volume")
    for view in views:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", view["id"]):
            raise ValueError("Unsafe keyview ID")
        pose = view["pose"]
        if len(pose) != 6 or not all(math.isfinite(v) for v in pose):
            raise ValueError("Pose must contain six finite xyz/rpy values")
        if not (abs(pose[0]) <= xy_limit and abs(pose[1]) <= xy_limit
                and 0.2 <= pose[2] <= height_limit):
            raise ValueError("Pose outside bounded indoor camera volume")


def camera_sdf(config: dict) -> str:
    """Совместимый вход для существующих конфигов съёмки Small House."""
    return render_camera_sdf(CameraSettings.from_mapping(config))


def blank_rgbd_record(record: dict) -> bool:
    """Определить кадр с одноцветным RGB и практически отсутствующей глубиной."""
    return record["rgb_std"] <= 1 and record["valid_depth_fraction"] <= .1


def remaining_config(capture: Path) -> dict:
    """Продолжить съёмку в новом каталоге, сохранив готовые виды в прежней записи."""
    config = json.loads((capture / "config.json").read_text())
    index = capture / "observations.json"
    observations = json.loads(index.read_text()) if index.exists() else []
    completed = set()
    for view in observations:
        for key in ("rgb", "depth"):
            path = capture / view[key]
            if not path.is_file() or hash_file(path) != view["sha256"][path.name]:
                raise ValueError("Cannot reuse damaged completed view: " + view["id"])
        completed.add(view["id"])
    config["views"] = [v for v in config["views"] if v["id"] not in completed]
    config["continuation_of"] = str(capture.resolve())
    return config


def execute(config: dict, output: Path) -> None:
    import rospy
    from cv_bridge import CvBridge
    from gazebo_msgs.srv import GetModelState, GetWorldProperties

    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", config)
    world = Path(config["world_path"]).resolve() if "world_path" in config else (
        HOUSE / "worlds/small_house.world")
    master = "http://127.0.0.1:11381"
    model_paths = [str(Path(path).resolve()) for path in
                   config.get("model_paths", [str(HOUSE / "models")])]
    resource_paths = [str(Path(path).resolve()) for path in
                      config.get("resource_paths", [])]
    if any(not Path(path).is_dir() for path in model_paths + resource_paths):
        raise FileNotFoundError("Configured Gazebo resource directory is missing")
    os.environ.update(
        ROS_MASTER_URI=master,
        ROS_IP="127.0.0.1",
        GAZEBO_MASTER_URI="http://127.0.0.1:11382",
        ROS_LOG_DIR=str(output / "ros-logs"),
        GAZEBO_MODEL_PATH=":".join(model_paths +
                                   [os.environ.get("GAZEBO_MODEL_PATH", "")]),
        GAZEBO_RESOURCE_PATH=":".join(resource_paths +
                                      [os.environ.get("GAZEBO_RESOURCE_PATH", "")]),
        GAZEBO_MODEL_DATABASE_URI="",
    )
    state = {"status": "running", "completed_views": []}
    process = None
    log = None
    camera = None
    settings = CameraSettings.from_mapping(config)
    deadline = time.monotonic() + 300
    resources = []
    next_sample = 0.0

    def check() -> None:
        nonlocal next_sample
        if time.monotonic() >= deadline or rospy.is_shutdown():
            raise RuntimeError("Camera survey timeout or ROS shutdown")
        if process is not None and process.poll() is not None:
            raise RuntimeError("Owned Gazebo exited")
        if time.monotonic() >= next_sample:
            resources.append(
                rss_for_environment("ROS_LOG_DIR", str(output / "ros-logs"))
            )
            write_json(output / "container-resources.json", resources)
            next_sample = time.monotonic() + 1

    def interrupted(signum, frame):
        raise KeyboardInterrupt("Camera survey interrupted")

    signal.signal(signal.SIGTERM, interrupted)
    try:
        for port in (11381, 11382):
            require_unused_port(port)
        if "world_path" in config:
            if not world.is_file() or hash_file(world) != config["world_sha256"]:
                raise RuntimeError("Configured SDF world missing or changed")
            commit = None
        else:
            commit = subprocess.check_output(
                ["git", "-C", str(HOUSE), "rev-parse", "HEAD"], text=True
            ).strip()
            if commit != HOUSE_COMMIT:
                raise RuntimeError("AWS assets differ from pinned commit")
        sdf = render_camera_sdf(settings)
        (output / "camera.sdf").write_text(sdf)
        write_json(
            output / "provenance.json",
            {
                "house_commit": commit,
                "scene_id": config.get("scene_id", "aws_small_house"),
                "world_sha256": hash_file(world),
                "runner_sha256": hash_file(Path(__file__)),
                "camera_sdf_sha256": hash_file(output / "camera.sdf"),
                "scenario": "independent camera teleport survey, no robot traversability claim",
            },
        )
        write_json(output / "status.json", state)
        log = (output / "gazebo.log").open("wb")
        process = subprocess.Popen(
            [
                "roslaunch",
                "-p",
                "11381",
                "gazebo_ros",
                "empty_world.launch",
                "world_name:=" + str(world),
                "gui:=false",
                "paused:=false",
                "use_sim_time:=true",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        # rospy выбирает часы при init_node. Ждём установки /use_sim_time,
        # иначе гонка запуска оставляет узел на системном времени.
        ready_until = time.monotonic() + 30
        while True:
            try:
                if rospy.get_param("/use_sim_time", False) is True:
                    break
            except Exception:
                pass  # master ещё запускается; ожидание ограничено сроком ниже
            if time.monotonic() >= ready_until:
                raise RuntimeError("Isolated ROS master did not enable sim time")
            time.sleep(0.1)
        rospy.init_node(
            "uirs_house_camera_survey", anonymous=True, disable_signals=True
        )
        signal.signal(signal.SIGINT, interrupted)
        expected_models = config.get("minimum_world_models")
        if expected_models is not None:
            if not isinstance(expected_models, int) or expected_models < 1:
                raise ValueError("minimum_world_models must be a positive integer")
            properties = rospy.ServiceProxy("/gazebo/get_world_properties", GetWorldProperties)
            while True:
                check()
                try:
                    world_state = properties()
                    if world_state.success and len(world_state.model_names) >= expected_models:
                        break
                except Exception:
                    pass
                time.sleep(0.25)
        camera = FreeCamera.spawn(settings, timeout_s=120)
        get_pose = rospy.ServiceProxy("/gazebo/get_model_state", GetModelState)
        assert_simulation(
            rospy.get_param("/use_sim_time", False),
            master,
            11381,
            get_pose(settings.model_name, "world").success,
        )
        info = camera.camera_info
        write_json(
            output / "camera.json",
            {
                "K": list(info.K),
                "D": list(info.D),
                "width": info.width,
                "height": info.height,
                "frame": info.header.frame_id,
                "depth_unit": "metre",
                "depth_convention": "optical Z, not Euclidean ray range",
                "model_name": settings.model_name,
                "namespace": settings.namespace,
                "horizontal_fov": settings.horizontal_fov,
                "near_m": settings.near_m,
                "far_m": settings.far_m,
                "update_hz": settings.update_hz,
            },
        )
        bridge = CvBridge()
        for view in config["views"]:
            check()
            rgb, depth, actual_pose = camera.capture(view["pose"], check)
            record = save_view(
                output,
                view,
                rgb,
                depth,
                actual_pose,
                bridge,
                settings,
            )
            if config.get("require_nonblank_rgbd", False) and blank_rgbd_record(record):
                raise RuntimeError(f"Пустой RGB-D кадр при загруженном мире: {view['id']}")
            state["completed_views"].append(record)
            write_json(output / "observations.json", state["completed_views"])
            write_json(output / "status.json", state)
            print(
                "CAPTURED",
                view["id"],
                "valid_depth",
                record["valid_depth_fraction"],
                flush=True,
            )
        state["status"] = "passed"
    except BaseException as exc:
        state.update(status="failed", error=repr(exc))
        raise
    finally:
        if camera is not None:
            camera.close()
        if process is not None:
            stop_group(process, grace=15)
        cleanup_owned_processes(output / "ros-logs")
        if log is not None:
            log.close()
        state["peak_sampled_container_rss_sum_bytes"] = max(
            (r["rss_sum_bytes"] for r in resources), default=0
        )
        write_json(output / "status.json", state)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/scenarios/house-camera.json"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--resume-from",
        type=Path,
        help="Verify completed frames and collect only remaining views into new output",
    )
    args = parser.parse_args()
    config = (
        remaining_config(args.resume_from)
        if args.resume_from
        else json.loads(args.config.read_text())
    )
    if not config["views"]:
        print("All views already saved and verified in", args.resume_from)
        return
    validate_views(config)
    print(
        json.dumps(
            {
                "views": len(config["views"]),
                "output": str(args.output),
                "execute": args.execute,
            }
        ),
        flush=True,
    )
    if args.execute:
        execute(config, args.output.resolve())


if __name__ == "__main__":
    main()
