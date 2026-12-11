#!/usr/bin/env python3
"""Record one Gazebo sensor bag + separate evaluation-only GT bag.

No automatic robot motion: run manual commands in another ROS terminal.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import rospy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Image


SENSOR_TOPICS = (
    "/clock", "/cmd_vel", "/odom", "/joint_states",
    "/tf", "/tf_static",
    "/uirs/front_camera/image_raw", "/uirs/front_camera/camera_info",
)
DEPTH_TOPIC = "/uirs/front_camera/depth"
GT_TOPIC = "/uirs/evaluation/ground_truth"


def stop_process(proc):
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGINT)
            proc.wait(timeout=20)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True,
                        help="unique session name, e.g. ref_001 or test_001")
    parser.add_argument("--seconds", type=float, default=45.0,
                        help="simulated seconds; issue motion commands in another terminal")
    parser.add_argument("--output-root", type=Path,
                        default=Path.home() / "workbench/visual-localization/data/recordings")
    parser.add_argument("--depth", action="store_true")
    args = parser.parse_args(rospy.myargv(argv=sys.argv)[1:])
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", args.run_id):
        parser.error("run-id must be a safe single directory name")
    if not 5 <= args.seconds <= 300:
        parser.error("seconds must be 5..300 simulated seconds")
    if not shutil.which("rosbag"):
        raise RuntimeError("rosbag must be installed inside the ROS Noetic container")

    rospy.init_node("uirs_session_recorder", anonymous=True)
    if not rospy.get_param("/use_sim_time", False):
        raise RuntimeError("Expected /use_sim_time=true; do not record the hardware robot")
    rospy.wait_for_service("/gazebo/get_model_state", timeout=10)
    rospy.wait_for_message("/uirs/front_camera/image_raw", Image, timeout=15)
    camera_info = rospy.wait_for_message(
        "/uirs/front_camera/camera_info", CameraInfo, timeout=15)
    rospy.wait_for_message("/odom", Odometry, timeout=10)
    topics = SENSOR_TOPICS
    if args.depth:
        rospy.wait_for_message(DEPTH_TOPIC, Image, timeout=20)
        topics += (DEPTH_TOPIC,)

    robot_xml = ET.fromstring(rospy.get_param("/robot_description"))
    camera_mount = robot_xml.find("./joint[@name='uirs_camera_mount']/origin")
    if camera_mount is None:
        raise RuntimeError("Missing camera mount in robot_description")
    camera_xyz = [float(v) for v in camera_mount.get("xyz").split()]
    camera_rpy = [float(v) for v in camera_mount.get("rpy").split()]

    session = args.output_root.expanduser().resolve() / args.run_id
    session.mkdir(parents=True, exist_ok=False)
    sensor_file = session / "sensors.bag"
    truth_file = session / "ground_truth.bag"
    procs = []
    logs = []

    def start(argv, logfile):
        stream = (session / logfile).open("wb")
        logs.append(stream)
        process = subprocess.Popen(argv, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        procs.append(process)
        return process

    success = False
    try:
        # Resolve beside this recorder: ROS overlays may contain several copies
        # of the package, making rosrun prompt interactively and never publish GT.
        start([sys.executable, str(Path(__file__).resolve().with_name("publish_ground_truth.py")),
               "--hz", "10"], "ground_truth_publisher.log")
        rospy.wait_for_message(GT_TOPIC, PoseStamped, timeout=15)
        start(["rosbag", "record", "-O", str(sensor_file), *topics],
              "sensors_recorder.log")
        start(["rosbag", "record", "-O", str(truth_file), GT_TOPIC],
              "truth_recorder.log")
        # Let both recorders subscribe; check their processes before the timed run.
        time.sleep(2.0)
        if any(p.poll() is not None for p in procs):
            raise RuntimeError("One of the recording processes exited before recording")
        start_time = rospy.Time.now().to_sec()
        if start_time <= 0:
            raise RuntimeError("Gazebo simulated time has not started")
        print("RECORDING", str(session), "for", args.seconds, "sim seconds", flush=True)
        print("Move robot now from another ROS terminal. GT is recorded separately.", flush=True)
        deadline = time.monotonic() + args.seconds * 15 + 60
        while not rospy.is_shutdown() and rospy.Time.now().to_sec() - start_time < args.seconds:
            if time.monotonic() > deadline:
                raise RuntimeError("Sim time stalled; aborting recording")
            if any(p.poll() is not None for p in procs):
                raise RuntimeError("A recording process terminated unexpectedly")
            time.sleep(.2)
        success = True
    finally:
        for p in reversed(procs):
            stop_process(p)
        for stream in logs:
            stream.close()

    if not success or not sensor_file.exists() or not truth_file.exists():
        raise RuntimeError("Recording incomplete; inspect *.log in " + str(session))
    manifest = {
        "schema_version": 1, "recording_id": args.run_id,
        "source": "gazebo", "time_domain": "ros_simulation_time",
        "camera_setup": {
            "camera_id": "uirs_front_camera",
            "camera_frame": camera_info.header.frame_id,
            "camera_mount_relative_to": "base_link",
            "camera_mount_xyz_m": camera_xyz,
            "camera_mount_rpy_rad": camera_rpy,
            "width": camera_info.width,
            "height": camera_info.height,
            "camera_matrix_K": list(camera_info.K),
            "distortion_model": camera_info.distortion_model,
            "distortion_D": list(camera_info.D),
        },
        "streams": [
            {"name": "sensors", "kind": "rosbag_observations",
             "file": "sensors.bag", "frame_id": "odom"}
        ],
        "evaluation_only": [
            {"name": "ground_truth", "kind": "ground_truth_pose",
             "file": "ground_truth.bag", "frame_id": "world"}
        ],
        "simulated_duration_requested_s": args.seconds,
        "sensor_topics": list(topics),
        "evaluation_topic": GT_TOPIC,
    }
    (session / "recording.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("SAVED", session / "recording.json")
    print("SENSOR", sensor_file, sensor_file.stat().st_size, "bytes")
    print("GT", truth_file, truth_file.stat().st_size, "bytes")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, rospy.ROSException, rospy.ServiceException, OSError) as error:
        print("ERROR: " + str(error), file=sys.stderr)
        sys.exit(1)
