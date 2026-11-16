#!/usr/bin/env python3
"""Measure unintended movement in Gazebo world coordinates over simulation time.

Simulation diagnostic, NOT a localization input. Does not publish /cmd_vel.

  rosrun uirs_youbot_sim check_stationary.py --duration 15 --max-drift 0.005
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time

import rospy
from gazebo_msgs.srv import GetModelState


def get_state(service):
    result = service(model_name="youbot", relative_entity_name="world")
    if not result.success:
        raise RuntimeError("Gazebo get_model_state failed: " + result.status_message)
    return result


def yaw_of(orientation):
    q = orientation
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=15.0, help="simulated seconds")
    parser.add_argument("--max-drift", type=float, default=0.005, help="meters, horizontal distance")
    parser.add_argument("--max-yaw", type=float, default=0.02, help="radians of unintended yaw change")
    args = parser.parse_args(rospy.myargv(argv=sys.argv)[1:])
    if not (1.0 <= args.duration <= 60.0):
        parser.error("--duration must be within 1..60 simulated seconds")
    if args.max_drift <= 0 or args.max_yaw <= 0:
        parser.error("limits must be positive")

    rospy.init_node("uirs_stationary_diagnostic", anonymous=True)
    rospy.wait_for_service("/gazebo/get_model_state", timeout=10.0)
    service = rospy.ServiceProxy("/gazebo/get_model_state", GetModelState)

    first = get_state(service)
    initial_stamp = first.header.stamp.to_sec()
    start_wall = time.monotonic()

    # Wall-time watchdog prevents an infinite wait when Gazebo is paused.
    # Use simulation timestamps for the actual measured interval.
    last = first
    while not rospy.is_shutdown():
        if time.monotonic() - start_wall > max(90.0, args.duration * 10):
            raise RuntimeError("Simulation time did not advance enough (Gazebo paused/slow?)")
        time.sleep(0.20)
        last = get_state(service)
        if last.header.stamp.to_sec() - initial_stamp >= args.duration:
            break

    dx = last.pose.position.x - first.pose.position.x
    dy = last.pose.position.y - first.pose.position.y
    yaw_change = math.atan2(
        math.sin(yaw_of(last.pose.orientation) - yaw_of(first.pose.orientation)),
        math.cos(yaw_of(last.pose.orientation) - yaw_of(first.pose.orientation)),
    )
    horizontal_drift = math.hypot(dx, dy)
    stable = horizontal_drift <= args.max_drift and abs(yaw_change) <= args.max_yaw

    report = {
        "experiment": "gazebo_stationary_base",
        "model": "youbot",
        "frame": "world",
        "simulated_seconds": round(last.header.stamp.to_sec() - initial_stamp, 3),
        "start_xy_m": [first.pose.position.x, first.pose.position.y],
        "end_xy_m": [last.pose.position.x, last.pose.position.y],
        "dx_m": dx,
        "dy_m": dy,
        "horizontal_drift_m": horizontal_drift,
        "yaw_change_rad": yaw_change,
        "max_drift_m": args.max_drift,
        "max_yaw_rad": args.max_yaw,
        "passed": stable,
    }
    print(json.dumps(report, indent=2))
    if not stable:
        rospy.logwarn("Unintended displacement detected; inspect steering PID and physics")
        return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (rospy.ROSException, rospy.ServiceException, RuntimeError) as error:
        print("ERROR: " + str(error), file=sys.stderr)
        sys.exit(1)
