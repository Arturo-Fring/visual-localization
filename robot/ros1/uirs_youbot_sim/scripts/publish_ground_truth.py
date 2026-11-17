#!/usr/bin/env python3
"""Publish evaluation-only Gazebo ground truth; NEVER connect to localization."""
import argparse
import sys

import rospy
from gazebo_msgs.srv import GetModelState
from geometry_msgs.msg import PoseStamped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hz", type=float, default=10)
    parser.add_argument("--model", default="youbot")
    args = parser.parse_args(rospy.myargv(argv=sys.argv)[1:])
    if not 1 <= args.hz <= 30:
        parser.error("--hz must be 1..30")
    rospy.init_node("uirs_evaluation_ground_truth", anonymous=True)
    if not rospy.get_param("/use_sim_time", False):
        raise RuntimeError("Ground truth publisher requires Gazebo simulated time")
    rospy.wait_for_service("/gazebo/get_model_state", timeout=15)
    gazebo = rospy.ServiceProxy("/gazebo/get_model_state", GetModelState)
    pub = rospy.Publisher("/uirs/evaluation/ground_truth", PoseStamped, queue_size=20)
    rate = rospy.Rate(args.hz)
    while not rospy.is_shutdown():
        reply = gazebo(model_name=args.model, relative_entity_name="world")
        if not reply.success:
            rospy.logwarn_throttle(5, "Unable to sample GT: %s", reply.status_message)
        else:
            msg = PoseStamped()
            msg.header.stamp = rospy.Time.now()
            msg.header.frame_id = "world"
            msg.pose = reply.pose
            pub.publish(msg)
        rate.sleep()


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, rospy.ROSException, rospy.ServiceException) as error:
        print("ERROR: " + str(error), file=sys.stderr)
        sys.exit(1)
