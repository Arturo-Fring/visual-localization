#!/usr/bin/env python3
"""Проехать проверенный маршрут в Gazebo, записать сенсоры и отдельные истинные позы."""

from __future__ import annotations
import argparse, json, math, os, signal, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from lab_simulation import (
    assert_simulation,
    require_unused_port,
    cleanup_owned_processes,
    ROS_SCRIPTS,
)
from uirs.research.lab import hash_file, write_json, stop_group, rss_for_environment
from uirs.research.route_control import velocity_to_waypoint


def execute(config: dict, output: Path) -> None:
    import rospy
    from gazebo_msgs.srv import GetModelState
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Image, CameraInfo
    from controller_manager_msgs.srv import ListControllers
    from tf.transformations import euler_from_quaternion

    certificate = Path(config["certificate"])
    proof = json.loads(certificate.read_text())
    if hash_file(certificate) != config["certificate_sha256"]:
        raise ValueError("Changed route certificate")
    if config["route_id"] not in proof["routes"]:
        raise ValueError("Uncertified route")
    route = proof["routes"][config["route_id"]]
    for path, checksum in proof["source_hashes"].items():
        if hash_file(Path(path)) != checksum:
            raise ValueError("Changed collision source")
    points = route["waypoints"]
    spawn = points[0]
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", config)
    write_json(output / "route-proof.json", proof)
    master = "http://127.0.0.1:11391"
    os.environ.update(
        ROS_MASTER_URI=master,
        ROS_IP="127.0.0.1",
        GAZEBO_MASTER_URI="http://127.0.0.1:11392",
        ROS_LOG_DIR=str(output / "ros-logs"),
        GAZEBO_MODEL_DATABASE_URI="",
    )
    source = Path.home() / "youbot_sim_ws/src/aws-robomaker-small-house-world"
    models = [Path(path) for path in config.get("model_paths", [str(source / "models")])]
    if any(not path.is_dir() for path in models):
        raise ValueError(f"Missing Gazebo model directory: {models}")
    os.environ["GAZEBO_MODEL_PATH"] = os.pathsep.join(
        [*map(str, models), os.environ.get("GAZEBO_MODEL_PATH", "")]
    )
    resources = [Path(path) for path in config.get("resource_paths", [])]
    if any(not path.is_dir() for path in resources):
        raise ValueError(f"Missing Gazebo resource directory: {resources}")
    if resources:
        os.environ["GAZEBO_RESOURCE_PATH"] = os.pathsep.join(
            [*map(str, resources), os.environ.get("GAZEBO_RESOURCE_PATH", "")]
        )

    os.environ["ROS_PACKAGE_PATH"] = (
        str(ROOT / "robot/ros1") + ":" + os.environ.get("ROS_PACKAGE_PATH", "")
    )
    processes = []
    logs = []
    publisher = None
    samples = []
    resources = []
    status = {"status": "running"}
    deadline = time.monotonic() + 600
    rgbd = bool(config.get("rgbd", False))

    def start(argv, name):
        stream = (output / name).open("wb")
        logs.append(stream)
        proc = subprocess.Popen(
            argv, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True
        )
        processes.append(proc)
        return proc

    def check():
        if time.monotonic() > deadline or rospy.is_shutdown():
            raise RuntimeError("Route deadline/shutdown")
        if processes[0].poll() is not None:
            raise RuntimeError("Gazebo exited")
        if __import__("shutil").disk_usage("/").free < 30_000_000_000:
            raise RuntimeError("Disk reserve reached")

    def stop():
        if publisher is not None:
            for _ in range(5):
                publisher.publish(Twist())
                time.sleep(0.03)

    def interrupted(signum, frame):
        raise KeyboardInterrupt("Interrupted route")

    signal.signal(signal.SIGTERM, interrupted)
    try:
        for port in (11391, 11392):
            require_unused_port(port)
        loop_world = config.get("world_path")
        if loop_world and (not Path(loop_world).is_file()
                           or hash_file(Path(loop_world)) != config["world_sha256"]):
            raise RuntimeError("Configured route world missing or changed")
        launch = ROOT / "robot/ros1/uirs_youbot_sim/launch" / (
            "first_room_mecanum.launch" if loop_world else "small_house_mecanum.launch")
        start(
            [
                "roslaunch",
                "-p",
                "11391",
                str(launch),
                "gui:=false",
                "spawn_x:=" + str(spawn[0]),
                "spawn_y:=" + str(spawn[1]),
                "spawn_yaw:=" + str(spawn[2]),
            ] + (["world_name:=" + str(loop_world)] if loop_world else [])
            + ([
                "camera_depth:=true",
                "model_builder:=" + str(ROS_SCRIPTS / "build_mecanum_model.py"),
                "robot_xacro:=" + str(launch.parent.parent / "urdf/youbot_with_camera.urdf.xacro"),
            ] if rgbd else []),
            "gazebo.log",
        )
        ready = time.monotonic() + 90
        while True:
            try:
                if rospy.get_param("/use_sim_time", False):
                    break
            except Exception:
                pass
            if processes[0].poll() is not None:
                raise RuntimeError("Gazebo launch exited before the sim clock")
            if time.monotonic() > ready:
                raise RuntimeError("No isolated sim clock parameter")
            time.sleep(0.1)
        rospy.init_node("uirs_house_route", anonymous=True, disable_signals=True)
        signal.signal(signal.SIGINT, interrupted)
        rospy.wait_for_service("/gazebo/get_model_state", timeout=90)
        state = rospy.ServiceProxy("/gazebo/get_model_state", GetModelState)
        for topic, kind in [
            ("/odom", Odometry),
            ("/uirs/front_camera/image_raw", Image),
            ("/uirs/front_camera/camera_info", CameraInfo),
        ]:
            rospy.wait_for_message(topic, kind, timeout=60)
        rospy.wait_for_service("/controller_manager/list_controllers", timeout=30)
        controllers = rospy.ServiceProxy(
            "/controller_manager/list_controllers", ListControllers
        )()
        if not any(
            c.name == "mecanum_base" and c.state == "running"
            for c in controllers.controller
        ):
            raise RuntimeError("No running mecanum controller")
        assert_simulation(
            rospy.get_param("/use_sim_time", False),
            master,
            11391,
            state("youbot", "world").success,
        )
        (output / "robot.urdf").write_text(rospy.get_param("/robot_description"))
        publisher = rospy.Publisher("/cmd_vel", Twist, queue_size=1)
        ready = time.monotonic() + 10
        while not publisher.get_num_connections():
            check()
            if time.monotonic() > ready:
                raise RuntimeError("No command subscriber")
            time.sleep(0.05)
        stop()
        recorder = start(
            [
                sys.executable,
                str(ROS_SCRIPTS / "record_session.py"),
                "--run-id",
                config["run_id"],
                "--seconds",
                str(config["record_seconds"]),
                "--output-root",
                str(output / "recordings"),
            ] + (["--depth"] if rgbd else []),
            "record.log",
        )
        while "RECORDING " not in (output / "record.log").read_text(errors="replace"):
            check()
            if recorder.poll() is not None:
                raise RuntimeError("Recorder failed")
            time.sleep(0.1)
        next_resource = 0
        last_clock = rospy.Time.now().to_sec()
        last_advance = time.monotonic()
        for index, (gx, gy, target_yaw) in enumerate(points[1:], 1):
            segment_deadline = time.monotonic() + 120
            while True:
                check()
                now = rospy.Time.now().to_sec()
                if now > last_clock:
                    last_clock = now
                    last_advance = time.monotonic()
                if now < last_clock or time.monotonic() - last_advance > 3:
                    raise RuntimeError("Stalled/backward clock")
                if time.monotonic() > segment_deadline:
                    raise RuntimeError("Waypoint stalled")
                pose = state("youbot", "world")
                assert_simulation(
                    rospy.get_param("/use_sim_time", False), master, 11391, pose.success
                )
                p, q = pose.pose.position, pose.pose.orientation
                roll, pitch, yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])
                if abs(roll) > 0.15 or abs(pitch) > 0.15 or not -0.05 < p.z < 0.5:
                    raise RuntimeError(f"Robot tipped/fell: xyz=({p.x:.3f}, {p.y:.3f}, {p.z:.3f}), "
                                       f"roll={roll:.3f}, pitch={pitch:.3f}")
                # Distance to certified segment; keep the physical swept disk within the extra corridor margin.
                ax, ay = points[index - 1][:2]
                dx, dy = gx - ax, gy - ay
                den = dx * dx + dy * dy
                u = (
                    max(0, min(1, ((p.x - ax) * dx + (p.y - ay) * dy) / den))
                    if den
                    else 0
                )
                if math.hypot(p.x - ax - u * dx, p.y - ay - u * dy) > 0.09:
                    raise RuntimeError("Robot left certified corridor")
                samples.append(
                    {"stamp": now, "x": p.x, "y": p.y, "yaw": yaw, "segment": index}
                )
                if (
                    math.hypot(gx - p.x, gy - p.y) < 0.035
                    and abs(
                        math.atan2(
                            math.sin(target_yaw - yaw), math.cos(target_yaw - yaw)
                        )
                    )
                    < 0.04
                ):
                    break
                if recorder.poll() is not None:
                    raise RuntimeError("Recorder ended before route")
                vx, vy, w = velocity_to_waypoint(
                    p.x, p.y, yaw, gx, gy, target_yaw, config["speed"]
                )
                cmd = Twist()
                cmd.linear.x = vx
                cmd.linear.y = vy
                cmd.angular.z = w
                publisher.publish(cmd)
                if time.monotonic() > next_resource:
                    resources.append(
                        rss_for_environment("ROS_LOG_DIR", str(output / "ros-logs"))
                    )
                    write_json(output / "motion-evaluation-only.json", samples)
                    next_resource = time.monotonic() + 2
                time.sleep(0.05)
            stop()
            write_json(
                output / "waypoint-checkpoint.json",
                {"reached": index, "total": len(points) - 1},
            )
        stop()
        status["route_completed"] = True
        if rgbd and recorder.poll() is None:
            recorder.send_signal(signal.SIGINT)
        while recorder.poll() is None:
            check()
            time.sleep(0.1)
        if recorder.returncode:
            raise RuntimeError("Recorder failed")
        session = output / "recordings" / config["run_id"]
        exporter = start(
            [
                sys.executable,
                str(ROS_SCRIPTS / "export_session.py"),
                "--session",
                str(session),
                "--image-hz",
                "1",
            ],
            "export.log",
        )
        while exporter.poll() is None:
            check()
            time.sleep(0.1)
        if exporter.returncode:
            raise RuntimeError("Exporter failed")
        import rosbag

        with rosbag.Bag(str(session / "sensors.bag")) as bag:
            topics = bag.get_type_and_topic_info().topics
            if rgbd and "/uirs/front_camera/depth" not in topics:
                raise RuntimeError("Missing depth in sensors")
            if any("ground_truth" in t or t.startswith("/gazebo/") for t in topics):
                raise RuntimeError("GT leaked into sensors")
        status.update(status="passed", session=str(session))
    except BaseException as exc:
        status.update(status="failed", error=repr(exc))
        raise
    finally:
        stop()
        write_json(output / "motion-evaluation-only.json", samples)
        write_json(output / "resources.json", resources)
        for process in reversed(processes):
            stop_group(process, grace=20)
        cleanup_owned_processes(output / "ros-logs")
        for stream in logs:
            stream.close()
        write_json(output / "status.json", status)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    config = json.loads(a.config.read_text())
    if a.execute:
        execute(config, a.output.resolve())
    else:
        print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
