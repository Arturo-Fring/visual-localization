"""Проверка позы, неоднозначности и запрета подсказок в API."""

import inspect
import unittest

import numpy as np
from graph import export
from locator import Locator, PlaceLocator, solve
from memory import Reachable


class Checks(unittest.TestCase):
    def test_pnp(self):
        points = np.random.default_rng(42).uniform([-2, -2, 4], [2, 2, 8], size=(60, 3))
        center = np.array([0.5, -0.35, 0.2])
        k = np.array([[300.0, 0, 240], [0, 300, 180], [0, 0, 1]])
        pix = (points - center) @ k.T
        uv = pix[:, :2] / pix[:, 2:]
        uv[:10] = 0
        result = solve(uv, points, k)
        self.assertIsNotNone(result)
        np.testing.assert_allclose(result[0], center, atol=1.0e-4)

    def test_planar(self):
        self.assertFalse(Locator.supported({"n": 80, "thickness": 0.002}))
        self.assertTrue(Locator.supported({"n": 15, "thickness": 0.2}))
        self.assertEqual(
            list(inspect.signature(PlaceLocator.locate).parameters),
            ["self", "rgb", "k"],
        )

    def test_graph(self):
        m = {
            "xyz": [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]],
            "labels": [0, 0, 1, 1],
            "edges": [[0, 1], [1, 2], [2, 3]],
            "centers": [0, 3],
            "audit": "unit",
        }
        data = export(m)
        self.assertEqual(data["place_edges"][0]["segments"], [[1, 2]])
        self.assertEqual(data["example"]["length_m"], 3)
        mem = Reachable(m)
        a = {"node": 0, "center": [0, 0, 0.5]}
        b = {"node": 1, "center": [3, 0, 0.5]}
        self.assertEqual(mem.step(a), a)
        self.assertEqual(mem.step(b)["node"], -1)
        for _ in range(12):
            mem.step({"node": -1})
        self.assertEqual(mem.step(b), b)


if __name__ == "__main__":
    unittest.main()
