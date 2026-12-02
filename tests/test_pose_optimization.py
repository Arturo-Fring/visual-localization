import unittest
import numpy as np
from uirs.research.pose_optimization import optimize_pose_graph


class OptimizationTests(unittest.TestCase):
    def test_loop_reduces_residual_and_preserves_gauge(self):
        def edge(a, b, x):
            t = np.eye(4)
            t[0, 3] = x
            return {"first": a, "second": b, "T_second_first": t.tolist(), "translation_scale": "metric"}

        result = optimize_pose_graph(
            ["a", "b", "c", "isolated"],
            [edge("a", "b", -1), edge("b", "c", -1), edge("a", "c", -2.3)],
        )
        self.assertLess(
            result["final_squared_residual"], result["initial_squared_residual"]
        )
        np.testing.assert_allclose(
            result["nodes"]["a"]["T_component_camera"], np.eye(4)
        )
        np.testing.assert_allclose(
            result["nodes"]["isolated"]["T_component_camera"], np.eye(4)
        )
        self.assertEqual(result["components"], 2)

    def test_tree_is_unchanged(self):
        t = np.eye(4)
        t[0, 3] = -2
        r = optimize_pose_graph(
            ["a", "b"], [{"first": "a", "second": "b", "T_second_first": t.tolist(), "translation_scale": "metric"}]
        )
        self.assertAlmostEqual(r["final_squared_residual"], 0)
        self.assertAlmostEqual(r["nodes"]["b"]["T_component_camera"][0][3], 2)


if __name__ == "__main__":
    unittest.main()
