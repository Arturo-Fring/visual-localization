import unittest, math
from uirs.research.route_control import velocity_to_waypoint


class ControlTests(unittest.TestCase):
    def test_world_velocity_is_rotated_into_robot_frame(self):
        vx, vy, w = velocity_to_waypoint(0, 0, math.pi / 2, 1, 0, math.pi / 2, 0.15)
        self.assertAlmostEqual(vx, 0, places=8)
        self.assertAlmostEqual(vy, -0.15)
        self.assertAlmostEqual(w, 0)

    def test_rotation_has_shortest_angle_and_bounded_speed(self):
        vx, vy, w = velocity_to_waypoint(0, 0, 3.13, 0, 0, -3.13, 0.1)
        self.assertLess(abs(w), 0.05)
        self.assertEqual(vx, 0)


if __name__ == "__main__":
    unittest.main()
