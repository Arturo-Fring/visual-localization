#!/usr/bin/env python3
"""Short SIMULATION-ONLY motion probe for X / Y / yaw and Gazebo GT.

Examples:
  rosrun uirs_youbot_sim probe_mecanum.py --axis y --speed 0.1
  rosrun uirs_youbot_sim probe_mecanum.py --axis yaw --speed 0.3
"""
import argparse
import json
import math
import sys
import time

import rospy
from gazebo_msgs.srv import GetModelState
from geometry_msgs.msg import Twist


def yaw(quat):
    return math.atan2(
        2 * (quat.w * quat.z + quat.x * quat.y),
        1 - 2 * (quat.y * quat.y + quat.z * quat.z),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--axis", choices=("x", "y", "yaw"), required=True)
    p.add_argument("--seconds", type=float, default=2.0)
    p.add_argument("--speed", type=float, required=True)
    args = p.parse_args(rospy.myargv(argv=sys.argv)[1:])
    if not (0 < args.seconds <= 3):
        p.error("--seconds must be in (0,3]")
    limit = 0.5 if args.axis == "yaw" else 0.3
    if not (0 < abs(args.speed) <= limit):
        p.error("absolute speed must be in (0,%s]" % limit)

    rospy.init_node("uirs_mecanum_probe", anonymous=True)
    rospy.wait_for_service("/gazebo/get_model_state", timeout=10.0)
    state = rospy.ServiceProxy("/gazebo/get_model_state", GetModelState)
    def get():
        msg = state(model_name="youbot", relative_entity_name="world")
        if not msg.success:
            raise RuntimeError(msg.status_message)
        return msg

    pub = rospy.Publisher("/cmd_vel", Twist, queue_size=10)
    deadline = time.monotonic() + 8
    while not rospy.is_shutdown() and pub.get_num_connections() == 0:
        if time.monotonic() >= deadline:
            raise RuntimeError("No /cmd_vel subscribers")
        time.sleep(.05)

    before = get()
    cmd = Twist()
    if args.axis == "yaw":
        cmd.angular.z = args.speed
    elif args.axis == "y":
        cmd.linear.y = args.speed
    else:
        cmd.linear.x = args.speed
    try:
        end = time.monotonic() + args.seconds
        while time.monotonic() < end and not rospy.is_shutdown():
            pub.publish(cmd)
            time.sleep(.05)
    finally:
        for _ in range(12):
            pub.publish(Twist())
            time.sleep(.05)

    after = get()
    a = yaw(before.pose.orientation)
    b = yaw(after.pose.orientation)
    delta_yaw = math.atan2(math.sin(b - a), math.cos(b - a))
    print(json.dumps({
        "axis": args.axis,
        "command_speed": args.speed,
        "wall_seconds_commanded": args.seconds,
        "sim_seconds_between_snapshots": (
            after.header.stamp - before.header.stamp
        ).to_sec(),
        "gt_delta_world_x_m": after.pose.position.x - before.pose.position.x,
        "gt_delta_world_y_m": after.pose.position.y - before.pose.position.y,
        "gt_delta_yaw_rad": delta_yaw,
        "note": "Ground truth for diagnostics only; wheel odometry must be checked separately.",
    }, indent=2))


if __name__ == "__main__":
    main()
