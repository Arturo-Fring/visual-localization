"""The camera motion contract can be checked without launching Gazebo."""

from types import SimpleNamespace as NS
import unittest

from uirs.research.free_camera import FreeCamera, quaternion_from_rpy


class CameraControlTests(unittest.TestCase):
    def test_capture_requires_attained_pose_and_fresh_pair(self):
        camera = FreeCamera.__new__(FreeCamera)
        camera.model_name = "virtual_camera"
        camera.model_state_type = lambda **kwargs: NS(
            pose=NS(position=NS(), orientation=NS()), **kwargs)
        requested = []
        camera.set_pose = lambda state: requested.append(state) or NS(success=True)
        q = quaternion_from_rpy(0, 0, 0)
        pose = NS(position=NS(x=1, y=2, z=1),
                  orientation=NS(x=q[0], y=q[1], z=q[2], w=q[3]))
        camera.get_pose = lambda model, frame: NS(success=True, pose=pose)
        camera.now_ns = lambda: 100
        camera.settle_ns = 400
        waits = []
        camera.synchronized = NS(wait=lambda earliest, timeout, check:
                                 waits.append((earliest, timeout)) or ("rgb", "depth"))
        camera.euler_from_quaternion = lambda q: (0, 0, 0)
        self.assertEqual(camera.capture([1, 2, 1, 0, 0, 0], lambda: None),
                         ("rgb", "depth", [1, 2, 1, 0, 0, 0]))
        self.assertEqual(waits, [(500, 15)])
        self.assertEqual(requested[0].model_name, "virtual_camera")
        pose.position.x = 1.1
        with self.assertRaisesRegex(RuntimeError, "did not reach"):
            camera.capture([1, 2, 1, 0, 0, 0], lambda: None)
        with self.assertRaisesRegex(ValueError, "finite"):
            camera.capture([1, 2, float("nan"), 0, 0, 0], lambda: None)


if __name__ == "__main__":
    unittest.main()
