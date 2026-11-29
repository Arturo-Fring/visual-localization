#!/usr/bin/env python3
"""Controlled RGB-D keyviews in pinned AWS Small House, without a robot driver."""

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
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from uirs.research.lab import hash_file, stop_group, write_json, rss_for_environment
from lab_simulation import (
    assert_simulation,
    cleanup_owned_processes,
    require_unused_port,
)

HOUSE = Path.home() / "youbot_sim_ws/src/aws-robomaker-small-house-world"
HOUSE_COMMIT = "dd44be6205b2e6577bf641300dacc1699cb2ca81"
MODEL = "uirs_survey_camera"


def quaternion_from_rpy(roll: float, pitch: float, yaw: float) -> list[float]:
    """Quaternion xyzw for Rz(yaw) Ry(pitch) Rx(roll), active link-to-world."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]


def world_from_optical(pose: list[float]) -> list[list[float]]:
    """T_world_optical maps optical points to world: p_w=R_wl R_lo p_o+t.

    Gazebo camera link: +X forward,+Y left,+Z up. ROS optical: +Z forward,
    +X right,+Y down. R_lo columns are (0,-1,0),(0,0,-1),(1,0,0).
    """
    x, y, z, qw = quaternion_from_rpy(*pose[3:])
    rotation = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * qw), 2 * (x * z + y * qw)],
        [2 * (x * y + z * qw), 1 - 2 * (x * x + z * z), 2 * (y * z - x * qw)],
        [2 * (x * z - y * qw), 2 * (y * z + x * qw), 1 - 2 * (x * x + y * y)],
    ]
    return [[-row[1], -row[2], row[0], pose[i]] for i, row in enumerate(rotation)] + [
        [0, 0, 0, 1]
    ]


def validate_views(config: dict) -> None:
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
    for view in views:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", view["id"]):
            raise ValueError("Unsafe keyview ID")
        pose = view["pose"]
        if len(pose) != 6 or not all(math.isfinite(v) for v in pose):
            raise ValueError("Pose must contain six finite xyz/rpy values")
        if not (abs(pose[0]) <= 15 and abs(pose[1]) <= 15 and 0.2 <= pose[2] <= 2):
            raise ValueError("Pose outside bounded indoor camera volume")


def camera_sdf(config: dict) -> str:
    """Static camera teleports intentionally; no inertial/physical robot model."""
    return """<sdf version="1.6"><model name="%s"><static>true</static>
<link name="camera_link"><gravity>false</gravity>
<sensor name="rgbd" type="depth"><always_on>true</always_on><update_rate>5</update_rate>
<camera><horizontal_fov>%s</horizontal_fov><image><width>%s</width><height>%s</height>
<format>R8G8B8</format></image><clip><near>0.05</near><far>15</far></clip></camera>
<plugin name="rgbd_ros" filename="libgazebo_ros_openni_kinect.so">
<robotNamespace>/uirs_survey</robotNamespace><cameraName>camera</cameraName>
<frameName>survey_camera_optical</frameName><imageTopicName>rgb</imageTopicName>
<cameraInfoTopicName>camera_info</cameraInfoTopicName><depthImageTopicName>depth</depthImageTopicName>
<depthImageCameraInfoTopicName>depth_info</depthImageCameraInfoTopicName>
<pointCloudTopicName>points</pointCloudTopicName><pointCloudCutoff>0.05</pointCloudCutoff>
<pointCloudCutoffMax>15</pointCloudCutoffMax><updateRate>0</updateRate>
</plugin></sensor></link></model></sdf>""" % (
        MODEL,
        config["horizontal_fov"],
        config["width"],
        config["height"],
    )


def remaining_config(capture: Path) -> dict:
    """Continue into a NEW output; completed views stay in their original capture."""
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


class SynchronizedImages:
    """Exact simulator timestamps; old pose frames are excluded by a lower bound."""

    def __init__(self) -> None:
        self.condition = threading.Condition()
        self.frames: dict = {}

    def receive(self, message, kind: str) -> None:
        with self.condition:
            stamp = message.header.stamp.to_nsec()
            self.frames.setdefault(stamp, {})[kind] = message
            for old in sorted(self.frames)[:-12]:
                del self.frames[old]
            self.condition.notify_all()

    def wait(self, earliest_ns: int, timeout_s: float, check) -> tuple:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            check()
            with self.condition:
                for stamp, pair in sorted(self.frames.items()):
                    if stamp >= earliest_ns and set(pair) == {"rgb", "depth"}:
                        return pair["rgb"], pair["depth"]
                self.condition.wait(0.1)
        available = {stamp: sorted(pair) for stamp, pair in self.frames.items()}
        raise RuntimeError(
            "No new exact-timestamp RGB/depth pair after pose settling: "
            + str(available)
        )


def save_view(output: Path, view: dict, rgb, depth, pose: list[float], bridge) -> dict:
    import cv2
    import numpy as np

    destination = output / "views" / view["id"]
    destination.mkdir(parents=True, exist_ok=False)
    color = bridge.imgmsg_to_cv2(rgb, desired_encoding="bgr8")
    if depth.encoding != "32FC1":
        raise ValueError(
            "Expected float32 optical-axis depth in metres, got " + depth.encoding
        )
    distances = np.asarray(
        bridge.imgmsg_to_cv2(depth, desired_encoding="passthrough"), dtype=np.float32
    )
    if distances.shape != color.shape[:2]:
        raise ValueError("RGB/depth dimensions differ")
    if not cv2.imwrite(str(destination / "rgb.png"), color):
        raise RuntimeError("RGB write failed")
    np.save(destination / "depth_m.npy", distances, allow_pickle=False)
    # Old ROS numpy warns on NaN comparison; invalid rays remain explicitly invalid.
    finite_distances = np.where(np.isfinite(distances), distances, 0)
    valid = (finite_distances > 0.05) & (finite_distances < 15)
    observed = {
        "id": view["id"],
        "stamp_ns": rgb.header.stamp.to_nsec(),
        "rgb": str((destination / "rgb.png").relative_to(output)),
        "depth": str((destination / "depth_m.npy").relative_to(output)),
        "depth_encoding": "float32 metres, optical Z; invalid NaN/Inf retained",
        "width": rgb.width,
        "height": rgb.height,
        "valid_depth_fraction": float(valid.mean()),
        "rgb_std": float(color.std()),
        "near_depth_fraction": float((valid & (finite_distances < 0.3)).mean()),
        "sha256": {p.name: hash_file(p) for p in destination.iterdir()},
    }
    truth = {
        "id": view["id"],
        "stamp_ns": observed["stamp_ns"],
        "requested_xyz_rpy": view["pose"],
        "actual_xyz_rpy": pose,
        "T_world_optical": world_from_optical(pose),
        "use": "evaluation or explicitly declared map-authoring only; not localizer input",
    }
    write_json(output / "evaluation" / (view["id"] + ".json"), truth)
    write_json(destination / "observation.json", observed)
    return observed


def execute(config: dict, output: Path) -> None:
    import rospy
    from cv_bridge import CvBridge
    from gazebo_msgs.msg import ModelState
    from gazebo_msgs.srv import SpawnModel, SetModelState, GetModelState
    from geometry_msgs.msg import Pose
    from sensor_msgs.msg import Image, CameraInfo
    from tf.transformations import euler_from_quaternion

    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", config)
    world = HOUSE / "worlds/small_house.world"
    master = "http://127.0.0.1:11381"
    os.environ.update(
        ROS_MASTER_URI=master,
        ROS_IP="127.0.0.1",
        GAZEBO_MASTER_URI="http://127.0.0.1:11382",
        ROS_LOG_DIR=str(output / "ros-logs"),
        GAZEBO_MODEL_PATH=str(HOUSE / "models")
        + ":"
        + os.environ.get("GAZEBO_MODEL_PATH", ""),
        GAZEBO_MODEL_DATABASE_URI="",
    )
    state = {"status": "running", "completed_views": []}
    process = None
    log = None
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
        commit = subprocess.check_output(
            ["git", "-C", str(HOUSE), "rev-parse", "HEAD"], text=True
        ).strip()
        if commit != HOUSE_COMMIT:
            raise RuntimeError("AWS assets differ from pinned commit")
        sdf = camera_sdf(config)
        (output / "camera.sdf").write_text(sdf)
        write_json(
            output / "provenance.json",
            {
                "house_commit": commit,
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
        # rospy chooses its clock during init_node. Wait until roslaunch has set
        # /use_sim_time; otherwise a startup race leaves this node on wall time.
        ready_until = time.monotonic() + 30
        while True:
            try:
                if rospy.get_param("/use_sim_time", False) is True:
                    break
            except Exception:
                pass  # master is still starting; bounded by the deadline below
            if time.monotonic() >= ready_until:
                raise RuntimeError("Isolated ROS master did not enable sim time")
            time.sleep(0.1)
        rospy.init_node(
            "uirs_house_camera_survey", anonymous=True, disable_signals=True
        )
        signal.signal(signal.SIGINT, interrupted)
        rospy.wait_for_service("/gazebo/spawn_sdf_model", timeout=120)
        spawn = rospy.ServiceProxy("/gazebo/spawn_sdf_model", SpawnModel)
        initial = Pose()
        initial.position.z = 1.1
        initial.orientation.w = 1
        spawned = spawn(MODEL, sdf, "/uirs_survey", initial, "world")
        if not spawned.success:
            raise RuntimeError(spawned.status_message)
        get_pose = rospy.ServiceProxy("/gazebo/get_model_state", GetModelState)
        set_pose = rospy.ServiceProxy("/gazebo/set_model_state", SetModelState)
        assert_simulation(
            rospy.get_param("/use_sim_time", False),
            master,
            11381,
            get_pose(MODEL, "world").success,
        )
        synchronized = SynchronizedImages()
        subscribers = [
            rospy.Subscriber(
                "/uirs_survey/camera/" + kind,
                Image,
                synchronized.receive,
                callback_args=kind,
                queue_size=4,
            )
            for kind in ("rgb", "depth")
        ]
        info = rospy.wait_for_message(
            "/uirs_survey/camera/camera_info", CameraInfo, timeout=30
        )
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
            },
        )
        bridge = CvBridge()
        for view in config["views"]:
            check()
            requested = ModelState(model_name=MODEL, reference_frame="world")
            p = view["pose"]
            (
                requested.pose.position.x,
                requested.pose.position.y,
                requested.pose.position.z,
            ) = p[:3]
            q = quaternion_from_rpy(*p[3:])
            (
                requested.pose.orientation.x,
                requested.pose.orientation.y,
                requested.pose.orientation.z,
                requested.pose.orientation.w,
            ) = q
            result = set_pose(requested)
            if not result.success:
                raise RuntimeError(result.status_message)
            earliest = rospy.Time.now().to_nsec() + 400_000_000
            rgb, depth = synchronized.wait(earliest, 15, check)
            actual = get_pose(MODEL, "world")
            if not actual.success:
                raise RuntimeError(actual.status_message)
            xyz = [
                actual.pose.position.x,
                actual.pose.position.y,
                actual.pose.position.z,
            ]
            aq = actual.pose.orientation
            actual_q = [aq.x, aq.y, aq.z, aq.w]
            if (
                math.sqrt(sum((a - b) ** 2 for a, b in zip(xyz, p))) > 1e-4
                or abs(sum(a * b for a, b in zip(q, actual_q))) < 1 - 1e-6
            ):
                raise RuntimeError("Virtual camera did not reach requested pose")
            record = save_view(
                output,
                view,
                rgb,
                depth,
                xyz + list(euler_from_quaternion(actual_q)),
                bridge,
            )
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
        for subscriber in subscribers:
            subscriber.unregister()
        state["status"] = "passed"
    except BaseException as exc:
        state.update(status="failed", error=repr(exc))
        raise
    finally:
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
