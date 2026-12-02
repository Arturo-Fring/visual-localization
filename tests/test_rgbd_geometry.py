import unittest

try:
    import numpy as np
except ImportError:
    np = None
from uirs.research.rgbd import backproject_pixels, relative_transform, pose_errors


@unittest.skipIf(np is None, "Run geometry tests in .lab/envs/cpu-geometry")
class RGBDGeometryTests(unittest.TestCase):
    def test_backprojection_rejects_invalid_samples_and_preserves_projection(self):
        k = np.array([[2, 0, 1], [0, 2, 1], [0, 0, 1]], float)
        depth = np.ones((3, 3)) * 4
        depth[0, 0] = np.nan
        pixels = np.array([[1, 1], [2, 1], [0, 0], [-10, 1], [float("nan"), 0]])
        points, valid = backproject_pixels(pixels, depth, k)
        np.testing.assert_array_equal(valid, [1, 1, 0, 0, 0])
        np.testing.assert_allclose(points, [[0, 0, 4], [2, 0, 4]])
        projected = points @ k.T
        np.testing.assert_allclose(
            projected[:, :2] / projected[:, 2, None], pixels[valid]
        )

    def test_relative_direction_and_errors(self):
        first = np.eye(4)
        second = np.eye(4)
        second[0, 3] = 2
        truth = relative_transform(first, second)
        self.assertEqual(truth[0, 3], -2)
        estimated = truth.copy()
        estimated[0, 3] += 0.25
        self.assertAlmostEqual(
            pose_errors(estimated, truth)["translation_error_m"], 0.25
        )
        self.assertEqual(pose_errors(estimated, truth)["rotation_error_deg"], 0)


@unittest.skipIf(np is None, "Run geometry tests in .lab/envs/cpu-geometry")
class PairEstimationTests(unittest.TestCase):
    def test_metric_pose_recovered_without_world_pose_input(self):
        import importlib.util
        from pathlib import Path

        spec = importlib.util.spec_from_file_location(
            "evaluate_pairs",
            Path(__file__).resolve().parents[1] / "scripts/lab_evaluate_pairs.py",
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        try:
            import pycolmap
        except ImportError:
            self.skipTest("Requires CPU geometry env")
        rng = np.random.default_rng(42)
        pixels = np.array(
            [(x, y) for y in range(20, 181, 20) for x in range(20, 181, 20)], float
        )
        depth = np.full((200, 200), np.nan)
        depth[pixels[:, 1].astype(int), pixels[:, 0].astype(int)] = rng.uniform(
            3, 7, len(pixels)
        )
        k = np.array([[180, 0, 100], [0, 180, 100], [0, 0, 1]], float)
        points, valid = backproject_pixels(pixels, depth, k)
        transformed = points + np.array([0.4, 0.1, 0.05])
        projected = transformed @ k.T
        second = projected[:, :2] / projected[:, 2, None]
        result = module.estimate_pair(pixels, second, k, 200, 200, depth)
        self.assertEqual(result["status"], "estimated")
        np.testing.assert_allclose(
            np.array(result["T_second_first"])[:3, 3], [0.4, 0.1, 0.05], atol=1e-5
        )


@unittest.skipIf(np is None, "Run geometry tests in .lab/envs/cpu-geometry")
class PoseMapTests(unittest.TestCase):
    def test_camera_coordinate_edges_produce_positive_world_motion(self):
        from uirs.research.pose_map import integrate_pose_forest

        first = np.eye(4)
        first[0, 3] = -1
        second = np.eye(4)
        second[0, 3] = -2
        graph = integrate_pose_forest(
            ["a", "b", "c", "isolated"],
            [
                {"first": "a", "second": "b", "T_second_first": first.tolist(), "translation_scale": "metric"},
                {"first": "b", "second": "c", "T_second_first": second.tolist(), "translation_scale": "metric"},
            ],
        )
        self.assertEqual(graph["components"], 2)
        self.assertAlmostEqual(graph["nodes"]["c"]["T_component_camera"][0][3], 3)
        self.assertFalse(graph["GT_used"])
