#!/usr/bin/env python3
"""Simulation-only camera-in-motion smoke check: image changes + odom moves."""
import argparse
import json
import math
import sys
import time
import zlib
from collections import deque

import rospy
from gazebo_msgs.srv import GetModelState
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--speed", type=float, default=0.1)
    args = parser.parse_args(rospy.myargv(argv=sys.argv)[1:])
    if not 0.5 <= args.seconds <= 3.0 or not 0 < args.speed <= 0.2:
        parser.error("seconds must be 0.5..3, speed must be in (0,0.2]")
    rospy.init_node("uirs_camera_motion_check", anonymous=True)
    rospy.wait_for_service("/gazebo/get_model_state", timeout=10)
    frames = deque(maxlen=200)

    def on_image(msg):
        frames.append((msg.header.stamp.to_sec(), zlib.crc32(msg.data),
                       msg.width, msg.height, msg.encoding))

    subscription = rospy.Subscriber("/uirs/front_camera/image_raw", Image,
                                    on_image, queue_size=3)
    info = rospy.wait_for_message("/uirs/front_camera/camera_info", CameraInfo, timeout=15)
    rospy.wait_for_message("/uirs/front_camera/image_raw", Image, timeout=15)
    odom_start = rospy.wait_for_message("/odom", Odometry, timeout=10)
    pub = rospy.Publisher("/cmd_vel", Twist, queue_size=4)
    deadline = time.monotonic() + 8
    while pub.get_num_connections() == 0 and not rospy.is_shutdown():
        if time.monotonic() > deadline:
            raise RuntimeError("No /cmd_vel subscriber")
        time.sleep(.05)
    command = Twist()
    command.linear.x = args.speed
    start = time.monotonic()
    try:
        while time.monotonic() - start < args.seconds and not rospy.is_shutdown():
            pub.publish(command)
            time.sleep(.05)
    finally:
        for _ in range(12):
            pub.publish(Twist())
            time.sleep(.05)

    odom_end = rospy.wait_for_message("/odom", Odometry, timeout=5)
    dx = odom_end.pose.pose.position.x - odom_start.pose.pose.position.x
    dy = odom_end.pose.pose.position.y - odom_start.pose.pose.position.y
    unique = len({r[1] for r in frames})
    stamps = len({r[0] for r in frames if r[0] > 0})
    dims_ok = (info.width >= 320 and info.height >= 240 and
               len(info.K) == 9 and info.K[0] > 0 and info.K[4] > 0)
    passed = unique >= 3 and stamps >= 3 and dims_ok and math.hypot(dx,dy) >= .03
    print(json.dumps({
        "passed": bool(passed), "frames_received": len(frames),
        "unique_image_checksums": unique, "unique_sim_stamps": stamps,
        "last_image": list(frames[-1][2:]) if frames else None,
        "camera_info": {"width": info.width, "height": info.height,
                        "fx": info.K[0], "fy": info.K[4],
                        "frame_id": info.header.frame_id},
        "wheel_odom_displacement_m": math.hypot(dx, dy),
        "note": "Checks freshness while moving; CRC changes do not establish VPR accuracy.",
    }, indent=2))
    subscription.unregister()
    if not passed:
        return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, rospy.ROSException, rospy.ServiceException) as error:
        print("ERROR: "+str(error), file=sys.stderr)
        sys.exit(1)
