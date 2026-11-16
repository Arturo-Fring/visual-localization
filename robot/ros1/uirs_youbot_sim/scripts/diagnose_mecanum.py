#!/usr/bin/env python3
"""Inspect commanded vs measured wheel speeds, odometry, and Gazebo ground truth.

Only runs in Gazebo and publishes a short, bounded command. No EtherCAT.
Usage: rosrun uirs_youbot_sim diagnose_mecanum.py --axis y --speed 0.1
"""
import argparse
import json
import math
import sys
import time

import rospy
from gazebo_msgs.srv import GetModelState
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState


CORNERS = ("fl", "fr", "bl", "br")
JOINTS = tuple("wheel_joint_" + name for name in CORNERS)


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y),
                      1 - 2 * (q.y * q.y + q.z * q.z))


def local_delta(first, second):
    x = second.pose.pose.position.x - first.pose.pose.position.x
    y = second.pose.pose.position.y - first.pose.pose.position.y
    heading = yaw_of(first.pose.pose.orientation)
    return [x * math.cos(heading) + y * math.sin(heading),
            -x * math.sin(heading) + y * math.cos(heading),
            math.atan2(
                math.sin(yaw_of(second.pose.pose.orientation) - heading),
                math.cos(yaw_of(second.pose.pose.orientation) - heading))]


def expected_joint_speeds(vx, vy, wz, wheel_radius, sep_x, sep_y):
    """Askenavn forward Mecanum formula, followed by its left-motor inversion.

    Tuple order: Gazebo joint velocities FL, FR, BL, BR.
    The matching sim URDF flips the axes of left wheel joints.
    """
    c = (sep_x + sep_y) / 2.0
    logical = ((vx - vy - c * wz) / wheel_radius,
               (vx + vy + c * wz) / wheel_radius,
               (vx + vy - c * wz) / wheel_radius,
               (vx - vy + c * wz) / wheel_radius)
    return (-logical[0], logical[1], -logical[2], logical[3])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--axis", choices=("x", "y", "yaw"), required=True)
    parser.add_argument("--speed", type=float, required=True)
    parser.add_argument("--seconds", type=float, default=2.0)
    args = parser.parse_args(rospy.myargv(argv=sys.argv)[1:])
    limit = 0.5 if args.axis == "yaw" else 0.3
    if not 0.0 < abs(args.speed) <= limit or not 0.5 <= args.seconds <= 3.0:
        parser.error("speed must be nonzero within the axis limit and seconds in [0.5, 3]")

    rospy.init_node("uirs_mecanum_diagnosis", anonymous=True)
    rospy.wait_for_service("/gazebo/get_model_state", timeout=8)
    gazebo = rospy.ServiceProxy("/gazebo/get_model_state", GetModelState)

    def gt():
        result = gazebo(model_name="youbot", relative_entity_name="world")
        if not result.success:
            raise RuntimeError(result.status_message)
        return result

    rospy.wait_for_service("/controller_manager/list_controllers", timeout=8)
    from controller_manager_msgs.srv import ListControllers
    list_controllers = rospy.ServiceProxy("/controller_manager/list_controllers", ListControllers)
    statuses = {c.name: c.state for c in list_controllers().controller}
    if statuses.get("mecanum_base") != "running":
        raise RuntimeError("Expected mecanum_base: running (got %s)" % statuses.get("mecanum_base"))

    radius = float(rospy.get_param("/mecanum_base/wheel_radius", 0.0475))
    sep_x = float(rospy.get_param("/mecanum_base/wheel_separation_x", 0.456))
    sep_y = float(rospy.get_param("/mecanum_base/wheel_separation_y", 0.316))
    if min(radius, sep_x, sep_y) <= 0:
        raise RuntimeError("Invalid wheel geometry in ROS params")

    vx = args.speed if args.axis == "x" else 0
    vy = args.speed if args.axis == "y" else 0
    wz = args.speed if args.axis == "yaw" else 0
    reference = expected_joint_speeds(vx, vy, wz, radius, sep_x, sep_y)

    latest = [None]
    def on_joint(msg):
        latest[0] = msg
    sub = rospy.Subscriber("/joint_states", JointState, on_joint, queue_size=10)
    joint_before = rospy.wait_for_message("/joint_states", JointState, timeout=8)
    odom_before = rospy.wait_for_message("/odom", Odometry, timeout=8)
    gt_before = gt()

    publisher = rospy.Publisher("/cmd_vel", Twist, queue_size=10)
    deadline = time.monotonic() + 8
    while publisher.get_num_connections() == 0 and not rospy.is_shutdown():
        if time.monotonic() > deadline:
            raise RuntimeError("No /cmd_vel subscriber")
        time.sleep(.05)

    cmd = Twist()
    cmd.linear.x, cmd.linear.y, cmd.angular.z = vx, vy, wz
    samples = []
    start_wall = time.monotonic()
    try:
        while not rospy.is_shutdown() and time.monotonic() - start_wall < args.seconds:
            publisher.publish(cmd)
            elapsed = time.monotonic() - start_wall
            if elapsed > args.seconds * .55 and latest[0] is not None:
                msg = latest[0]
                velocities = dict(zip(msg.name, msg.velocity))
                if all(j in velocities for j in JOINTS):
                    samples.append([float(velocities[j]) for j in JOINTS])
            time.sleep(.05)
    finally:
        for _ in range(12):
            publisher.publish(Twist())
            time.sleep(.05)

    gt_after = gt()
    odom_after = rospy.wait_for_message("/odom", Odometry, timeout=5)
    joint_after = rospy.wait_for_message("/joint_states", JointState, timeout=5)

    # Askenavn's odometry is computed from wheel-joint POSITIONS, not measured
    # wheel velocities. A position-wrap/reset can therefore corrupt odometry
    # even when the velocity-controller tracks commands accurately.
    start_pos = dict(zip(joint_before.name, joint_before.position))
    end_pos = dict(zip(joint_after.name, joint_after.position))
    if not all(j in start_pos and j in end_pos for j in JOINTS):
        raise RuntimeError("Missing wheel joint positions in /joint_states")
    joint_position_delta = [
        float(end_pos[j] - start_pos[j]) for j in JOINTS
    ]
    logical_delta = (-joint_position_delta[0], joint_position_delta[1],
                     -joint_position_delta[2], joint_position_delta[3])
    k = (sep_x + sep_y) / 2.0
    body_from_joint_positions = [
        radius / 4.0 * sum(logical_delta),
        radius / 4.0 * (
            -logical_delta[0] + logical_delta[1] +
            logical_delta[2] - logical_delta[3]),
        radius / (4.0 * k) * (
            -logical_delta[0] + logical_delta[1] -
            logical_delta[2] + logical_delta[3]),
    ]
    if not samples:
        raise RuntimeError("No /joint_states samples for wheel joints while commanding")

    averages = [sum(row[i] for row in samples) / len(samples) for i in range(4)]
    status = []
    for ref, seen in zip(reference, averages):
        if abs(seen) < max(0.2, abs(ref) * 0.15):
            status.append("near_zero")
        elif seen * ref < 0:
            status.append("WRONG_SIGN")
        else:
            status.append("correct_sign")

    # Gazebo GetModelState has pose, not nav_msgs/Odometry layout.
    class P:
        pass
    first = P()
    first.pose = P()
    first.pose.pose = gt_before.pose
    second = P()
    second.pose = P()
    second.pose.pose = gt_after.pose

    print(json.dumps({
        "axis": args.axis,
        "speed": args.speed,
        "command_wall_seconds": args.seconds,
        "sim_seconds": (gt_after.header.stamp - gt_before.header.stamp).to_sec(),
        "expected_Gazebo_joint_rad_s": dict(zip(JOINTS, [round(n, 4) for n in reference])),
        "measured_joint_mean_rad_s": dict(zip(JOINTS, [round(n, 4) for n in averages])),
        "joint_signs": dict(zip(JOINTS, status)),
        "wheel_samples": len(samples),
        "wheel_joint_position_delta_rad": dict(zip(
            JOINTS, [round(value, 4) for value in joint_position_delta]
        )),
        "kinematic_from_joint_positions_delta_x_y_yaw": body_from_joint_positions,
        "odom_local_delta_x_y_yaw": local_delta(odom_before, odom_after),
        "gazebo_gt_local_delta_x_y_yaw": local_delta(first, second),
        "notes": [
            "joint velocities are taken in latter 45% of command",
            "joint position deltas approximate the full command+stop interval",
            "large mismatches between wheel-position kinematics and /odom suggest odometry integration errors",
            "odom comes from Askenavn wheel integration, not Gazebo GT",
            "GT deltas are transformed to initial robot frame",
            "joint sign agreement does NOT prove friction/contact correctness"
        ]
    }, indent=2))
    sub.unregister()


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, rospy.ROSException, rospy.ServiceException) as error:
        print("ERROR: " + str(error), file=sys.stderr)
        sys.exit(1)
