"""Сенсорная запись камеры не должна содержать истинную позу."""

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import numpy as np

from uirs.research.free_camera import CameraSettings
from uirs.workflows.camera_capture import save_view


class CameraCaptureWorkflowTests(unittest.TestCase):
    def test_sensor_and_ground_truth_are_written_separately(self):
        class Bridge:
            def imgmsg_to_cv2(self, message, desired_encoding):
                return message.array

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            stamp = NS(to_nsec=lambda: 123)
            rgb = NS(header=NS(stamp=stamp), width=4, height=3,
                     array=np.zeros((3, 4, 3), dtype=np.uint8))
            depth = NS(encoding="32FC1", array=np.ones((3, 4), dtype=np.float32))
            view = {"id": "frame", "pose": [1, 2, 1, 0, 0, 0]}
            observed = save_view(output, view, rgb, depth, view["pose"],
                                 Bridge(), CameraSettings(width=4, height=3))
            truth = json.loads((output / "evaluation/frame.json").read_text())
            self.assertNotIn("T_world_optical", observed)
            self.assertNotIn("actual_xyz_rpy", observed)
            self.assertEqual(truth["T_world_optical"][0][3], 1)
            self.assertEqual(observed["depth_encoding"],
                             "float32 metres, optical Z; invalid NaN/Inf retained")


if __name__ == "__main__":
    unittest.main()
