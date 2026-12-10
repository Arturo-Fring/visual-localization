"""Контракт движения камеры проверяется без запуска Gazebo."""

from types import SimpleNamespace as NS
import unittest
import xml.etree.ElementTree as ET

from uirs.research.free_camera import (
    CameraSettings, FreeCamera, camera_sdf, quaternion_from_rpy,
)


class CameraControlTests(unittest.TestCase):
    def test_close_releases_only_owned_virtual_camera_once(self):
        camera = FreeCamera.__new__(FreeCamera)
        camera.model_name = "test_cam"
        events = []
        camera.subscribers = [NS(unregister=lambda: events.append("unsubscribe"))]
        camera.delete_model = lambda name: events.append(("delete", name))
        camera.owns_model = True
        camera.close()
        camera.close()
        self.assertEqual(events, ["unsubscribe", ("delete", "test_cam")])

    def test_sdf_uses_nondefault_sensor_settings_consistently(self):
        settings = CameraSettings(
            model_name="test_cam", namespace="/test_cam", width=400,
            height=300, horizontal_fov=1.0, near_m=0.1, far_m=8.0,
            update_hz=7.5,
        )
        root = ET.fromstring(camera_sdf(settings))
        self.assertEqual(root.find("./model").attrib["name"], "test_cam")
        self.assertEqual(root.findtext(".//image/width"), "400")
        self.assertEqual(root.findtext(".//image/height"), "300")
        self.assertEqual(root.findtext(".//horizontal_fov"), "1.0")
        self.assertEqual(root.findtext(".//sensor/update_rate"), "7.5")
        self.assertEqual(root.findtext(".//clip/near"), "0.1")
        self.assertEqual(root.findtext(".//clip/far"), "8.0")
        self.assertEqual(root.findtext(".//pointCloudCutoff"), "0.1")
        self.assertEqual(root.findtext(".//pointCloudCutoffMax"), "8.0")
        self.assertEqual(root.findtext(".//robotNamespace"), "/test_cam")
        self.assertEqual(root.findtext(".//frameName"), "test_cam_optical")
        self.assertEqual(root.findtext(".//Cx"), "199.5")
        self.assertEqual(root.findtext(".//Cy"), "149.5")
        self.assertEqual(root.findtext(".//CxPrime"), "199.5")

    def test_invalid_sensor_settings_are_rejected_before_spawn(self):
        for kwargs in (
            {"near_m": 0}, {"near_m": 5, "far_m": 4},
            {"update_hz": float("nan")}, {"width": 0},
            {"namespace": "/bad name"}, {"model_name": "../other"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                CameraSettings(**kwargs)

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
