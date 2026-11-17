#!/usr/bin/env python3
"""Export ROS1 Noetic bag to timestamped PNG/CSV; keep evaluation GT separate.

No OpenCV, cv_bridge, PyTorch or GPU in ROS container.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import struct
import sys
import zlib


def yaw_of(q):
    return math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))


def png_chunk(tag, data):
    body = tag + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xffffffff)


def image_as_png(msg):
    """Sensor Image -> lossless RGB PNG (rgb8/bgr8/rgba8/bgra8/mono8)."""
    encoding = msg.encoding.lower()
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}
    if encoding not in channels:
        raise ValueError("Unsupported image encoding %r" % msg.encoding)
    if not 1 <= msg.width <= 8192 or not 1 <= msg.height <= 8192:
        raise ValueError("Invalid camera image dimensions")
    count = channels[encoding]
    width, height, step = msg.width, msg.height, msg.step
    source = bytes(msg.data)
    if step < width * count or len(source) != step * height:
        raise ValueError("Invalid image byte layout")
    scanlines = bytearray()
    for row in range(height):
        scanlines.append(0)  # PNG filtering: none
        data = source[row * step : row * step + width * count]
        if count == 1:
            for value in data:
                scanlines.extend((value, value, value))
        elif encoding in ("rgb8", "rgba8"):
            for col in range(width):
                scanlines.extend(data[col * count : col * count + 3])
        else:
            for col in range(width):
                b, g, r = data[col * count : col * count + 3]
                scanlines.extend((r, g, b))
    header = b"\x89PNG\r\n\x1a\n"
    return (header + png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + png_chunk(b"IDAT", zlib.compress(bytes(scanlines), 6)) + png_chunk(b"IEND", b""))


def csv_save(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def pose_values(position, orientation):
    return (float(position.x), float(position.y), float(yaw_of(orientation)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--session", type=Path, required=True)
    p.add_argument("--image-hz", type=float, default=2.0, help="max exported frame rate")
    args = p.parse_args()
    if not 0.2 <= args.image_hz <= 10:
        p.error("image-hz must be 0.2..10")

    # Import only at runtime; stdlib-only tests can import PNG functions anywhere.
    try:
        import rosbag
    except ImportError as exc:
        raise RuntimeError("Run export in ROS Noetic container: rosbag module required") from exc

    session = args.session.expanduser().resolve()
    doc = json.loads((session / "recording.json").read_text(encoding="utf-8"))
    if doc.get("source") != "gazebo" or doc.get("time_domain") != "ros_simulation_time":
        raise RuntimeError("Only Gazebo ROS simulation recordings are supported")
    sensor = session / "sensors.bag"
    truth = session / "ground_truth.bag"
    if not sensor.is_file() or not truth.is_file():
        raise FileNotFoundError("Expected sensors.bag and ground_truth.bag")
    frames = []
    odom = []
    commands = []
    info = None
    last_image = -float("inf")
    image_dir = session / "derived" / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    with rosbag.Bag(str(sensor)) as bag:
        for topic, msg, _ in bag.read_messages(topics=[
            "/uirs/front_camera/image_raw", "/uirs/front_camera/camera_info",
            "/odom", "/cmd_vel",
        ]):
            if topic == "/uirs/front_camera/image_raw":
                stamp = msg.header.stamp.to_sec()
                if stamp <= 0 or stamp < last_image + 1.0 / args.image_hz - 1e-5:
                    continue
                last_image = stamp
                name = "frame_%06d.png" % len(frames)
                (image_dir / name).write_bytes(image_as_png(msg))
                frames.append({"stamp": "%.9f" % stamp,
                               "image_path": "derived/images/" + name,
                               "frame_id": msg.header.frame_id})
            elif topic == "/odom":
                stamp = msg.header.stamp.to_sec()
                x,y,yaw = pose_values(msg.pose.pose.position, msg.pose.pose.orientation)
                odom.append({"stamp": "%.9f" % stamp, "x": x, "y": y, "yaw": yaw,
                             "vx": msg.twist.twist.linear.x, "vy": msg.twist.twist.linear.y,
                             "wz": msg.twist.twist.angular.z})
            elif topic == "/cmd_vel":
                commands.append({"stamp": "%.9f" % _.to_sec(),
                                 "vx": msg.linear.x, "vy": msg.linear.y, "wz": msg.angular.z})
            elif topic == "/uirs/front_camera/camera_info":
                info = {"stamp": msg.header.stamp.to_sec(),
                        "frame_id": msg.header.frame_id, "width": msg.width,
                        "height": msg.height, "distortion_model": msg.distortion_model,
                        "K": list(msg.K), "D": list(msg.D)}

    ground = []
    with rosbag.Bag(str(truth)) as bag:
        for _, msg, _ in bag.read_messages(topics=["/uirs/evaluation/ground_truth"]):
            x,y,yaw = pose_values(msg.pose.position, msg.pose.orientation)
            ground.append({"stamp": "%.9f" % msg.header.stamp.to_sec(),
                           "x": x, "y": y, "yaw": yaw,
                           "frame_id": msg.header.frame_id})

    if not frames or not odom or not ground or info is None:
        raise RuntimeError("Incomplete recording: need camera+camera_info+odom+GT")
    csv_save(session / "derived" / "frames.csv", ["stamp","image_path","frame_id"], frames)
    csv_save(session / "derived" / "odom.csv", ["stamp","x","y","yaw","vx","vy","wz"], odom)
    csv_save(session / "derived" / "commands.csv", ["stamp","vx","vy","wz"], commands)
    csv_save(session / "evaluation" / "ground_truth.csv",
             ["stamp","x","y","yaw","frame_id"], ground)
    (session / "derived" / "camera_info.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"session":str(session), "frames":len(frames), "odom":len(odom),
                      "ground_truth_evaluation_only":len(ground),
                      "commands":len(commands),
                      "sensor_index":"derived/frames.csv",
                      "evaluation_index":"evaluation/ground_truth.csv"},indent=2))


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError, json.JSONDecodeError) as error:
        print("ERROR: "+str(error), file=sys.stderr)
        sys.exit(1)
