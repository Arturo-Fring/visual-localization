#!/usr/bin/env python3
"""Move ONLY the simulated youBot briefly, then publish an explicit stop.

Example: rosrun uirs_youbot_sim move_forward.py --seconds 2 --speed 0.2
"""
from __future__ import annotations

import argparse
import time

import rospy
from geometry_msgs.msg import Twist


def main() -> None:
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument("--seconds", type=float, default=2.0)
    arguments.add_argument("--speed", type=float, default=0.2)
    options = arguments.parse_args(rospy.myargv()[1:])

    if not 0.0 < options.seconds <= 3.0:
        arguments.error("--seconds must be between 0 and 3")
    if not 0.0 < options.speed <= 0.3:
        arguments.error("--speed must be between 0 and 0.3 m/s")

    rospy.init_node("uirs_move_forward", anonymous=True)

    # Do not accidentally command a physical robot connected to another ROS master.
    rospy.wait_for_service("/gazebo/get_model_state", timeout=8.0)
    publisher = rospy.Publisher("/cmd_vel", Twist, queue_size=10)

    connection_deadline = time.monotonic() + 8.0
    while publisher.get_num_connections() == 0 and not rospy.is_shutdown():
        if time.monotonic() >= connection_deadline:
            raise RuntimeError("No controller connected to /cmd_vel")
        time.sleep(0.05)

    command = Twist()
    command.linear.x = options.speed
    stop = Twist()

    try:
        rospy.loginfo("Driving forward at %.2f m/s for %.1f s", options.speed, options.seconds)
        deadline = time.monotonic() + options.seconds
        while time.monotonic() < deadline and not rospy.is_shutdown():
            publisher.publish(command)
            time.sleep(0.05)
    finally:
        rospy.loginfo("Sending stop command")
        for _ in range(12):
            try:
                publisher.publish(stop)
            except rospy.ROSException:
                break
            time.sleep(0.05)


if __name__ == "__main__":
    main()
