"""Workflow графа пар проверяется на сохранённых RGB без PoseLib и GPU."""

import tempfile
from pathlib import Path
import unittest

import cv2
import numpy as np

from uirs.research.lab import hash_file
from uirs.workflows.pose_pair_graph import build_pose_pair_graph


class PairGraphWorkflowTests(unittest.TestCase):
    def test_build_keeps_unknown_scale_and_separate_observation_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.png"
            cv2.imwrite(str(path), np.zeros((20, 20, 3), dtype=np.uint8))
            rows = [{"id": name, "rgb": str(path), "sha256": hash_file(path)}
                    for name in ("a", "b")]
            camera = {"K": [100, 0, 10, 0, 100, 10, 0, 0, 1],
                      "width": 20, "height": 20}
            points = np.zeros((8, 2))
            transform = np.eye(4)
            transform[0, 3] = 1
            graph = build_pose_pair_graph(
                rows, camera, [["a", "b"]],
                matcher=lambda _a, _b: (points, points),
                estimator=lambda *_args: {"status": "estimated", "inliers": 8,
                                          "T_second_first": transform.tolist(),
                                          "translation_scale": "unknown"},
            )
            self.assertEqual(graph["nodes"][0]["id"], "a")
            self.assertEqual(graph["edges"][0]["translation_scale"], "unknown")
            self.assertEqual(graph["edges"][0]["source"], "a")
            self.assertTrue(graph["rgb_only"])


if __name__ == "__main__":
    unittest.main()
