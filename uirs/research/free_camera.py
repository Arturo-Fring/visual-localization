"""Programmatic control of the *virtual* Gazebo RGB-D camera.

The experiment runner owns Gazebo launch and creates this camera after its
model is spawned. `capture` teleports only the named virtual camera, waits for
a fresh synchronized RGB/depth pair, and checks the attained ground-truth pose.
It does not command the robot. Importing this module does not initialize ROS.
"""

from __future__ import annotations

import math
from typing import Callable


def quaternion_from_rpy(roll: float, pitch: float, yaw: float) -> list[float]:
    """Return xyzw for the active link-to-world rotation Rz(yaw)Ry(pitch)Rx(roll)."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return [sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy]


class FreeCamera:
    """One already-spawned Gazebo camera, independent of the youBot driver.

    `capture` returns ROS RGB/depth messages and the verified actual xyz/rpy
    in metres/radians. The caller decides how to save pixels and must keep the
    actual pose in a separate evaluation store, never in localizer inputs.
    """

    def __init__(self, model_name: str, synchronized, *, settle_ns: int = 400_000_000):
        import rospy
        from gazebo_msgs.msg import ModelState
        from gazebo_msgs.srv import SetModelState, GetModelState
        from tf.transformations import euler_from_quaternion

        self.model_name = model_name
        self.synchronized = synchronized
        self.set_pose = rospy.ServiceProxy("/gazebo/set_model_state", SetModelState)
        self.get_pose = rospy.ServiceProxy("/gazebo/get_model_state", GetModelState)
        self.model_state_type = ModelState
        self.now_ns = lambda: rospy.Time.now().to_nsec()
        self.euler_from_quaternion = euler_from_quaternion
        self.settle_ns = settle_ns

    def capture(self, xyz_rpy: list[float], check: Callable[[], None]) -> tuple[object, object, list[float]]:
        """Move to one 6-DoF pose and return an exact-timestamp fresh RGB-D pair."""
        if len(xyz_rpy) != 6 or not all(math.isfinite(v) for v in xyz_rpy):
            raise ValueError("Expected finite xyz/rpy pose in metres/radians")
        request = self.model_state_type(model_name=self.model_name, reference_frame="world")
        request.pose.position.x, request.pose.position.y, request.pose.position.z = xyz_rpy[:3]
        q = quaternion_from_rpy(*xyz_rpy[3:])
        (request.pose.orientation.x, request.pose.orientation.y,
         request.pose.orientation.z, request.pose.orientation.w) = q
        result = self.set_pose(request)
        if not result.success:
            raise RuntimeError(result.status_message)
        earliest = self.now_ns() + self.settle_ns
        rgb, depth = self.synchronized.wait(earliest, 15, check)
        actual = self.get_pose(self.model_name, "world")
        if not actual.success:
            raise RuntimeError(actual.status_message)
        xyz = [actual.pose.position.x, actual.pose.position.y, actual.pose.position.z]
        aq = actual.pose.orientation
        actual_q = [aq.x, aq.y, aq.z, aq.w]
        if (math.dist(xyz, xyz_rpy[:3]) > 1e-4 or
                abs(sum(a * b for a, b in zip(q, actual_q))) < 1 - 1e-6):
            raise RuntimeError("Virtual camera did not reach requested pose")
        return rgb, depth, xyz + list(self.euler_from_quaternion(actual_q))
