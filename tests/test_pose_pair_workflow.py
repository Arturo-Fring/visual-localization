"""Workflow графа пар проверяется на сохранённых RGB без PoseLib и GPU."""

import tempfile
from pathlib import Path
import unittest

import cv2
import numpy as np

from uirs.research.lab import hash_file
from uirs.workflows.pose_pair_graph import build_pose_pair_graph


class PairGraphWorkflowTests(unittest.TestCase):
    def test_detector_free_matcher_and_resized_calibration(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.png"
            cv2.imwrite(str(path), np.zeros((40, 60, 3), dtype=np.uint8))
            rows = [{"id": name, "rgb": str(path), "sha256": hash_file(path)}
                    for name in ("a", "b")]
            observed = {}

            def pair_matcher(first, second):
                observed["shape"] = first.shape
                return np.zeros((8, 2)), np.zeros((8, 2))

            def estimator(first, second, k, width, height):
                observed["camera"] = (k.copy(), width, height)
                return {"status": "estimated", "translation_scale": "unknown",
                        "T_second_first": np.eye(4).tolist()}

            graph = build_pose_pair_graph(
                rows, {"K": [100, 0, 30, 0, 80, 20, 0, 0, 1],
                       "width": 60, "height": 40}, [["a", "b"]],
                pair_matcher=pair_matcher, matcher_name="LoFTR Indoor",
                estimator=estimator, estimator_name="test pose",
                resize=(30, 20),
            )
            self.assertEqual(observed["shape"], (20, 30, 3))
            np.testing.assert_allclose(observed["camera"][0],
                                       [[50, 0, 15], [0, 40, 10], [0, 0, 1]])
            self.assertEqual(observed["camera"][1:], (30, 20))
            self.assertEqual(graph["method"], "LoFTR Indoor → test pose")

    def test_custom_model_requires_explicit_metadata(self):
        with self.assertRaisesRegex(ValueError, "matcher_name"):
            build_pose_pair_graph([], {"K": np.eye(3).ravel(), "width": 20,
                                       "height": 20}, [],
                                  pair_matcher=lambda _a, _b: ([], []))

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
                matcher_name="test matcher", estimator_name="test estimator",
                estimator=lambda *_args: {"status": "estimated", "inliers": 8,
                                          "T_second_first": transform.tolist(),
                                          "translation_scale": "unknown"},
            )
            self.assertEqual(graph["nodes"][0]["id"], "a")
            self.assertEqual(graph["edges"][0]["translation_scale"], "unknown")
            self.assertEqual(graph["edges"][0]["source"], "a")
            self.assertTrue(graph["rgb_only"])
            self.assertEqual(graph["method"], "test matcher → test estimator")


if __name__ == "__main__":
    unittest.main()
