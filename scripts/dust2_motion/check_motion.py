"""Проверка преобразований, отбора наблюдений и причинности."""

import unittest

import numpy as np
from common import D, K, apply, sim3
from sequence import Confirm


class Motion(unittest.TestCase):
    def test_alignment(self):
        points = np.random.default_rng(42).normal(size=(40, 3))
        r = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        for metric, scale in [(True, 1), (False, 2.1)]:
            target = points @ r * scale + [1, 2, -1]
            tr = sim3(points, target, metric)
            np.testing.assert_allclose(apply(points, tr), target, atol=1e-10)
            self.assertAlmostEqual(np.linalg.det(tr[1]), 1)
            self.assertAlmostEqual(tr[0], scale)

    def test_tracks(self):
        data = dict(np.load(D / "loops/sparse.npz"))
        self.assertTrue(data["valid"][data["view"]].all())
        T = data["T"][data["view"]]
        local = np.einsum("ni,nij->nj", data["xyz"] - T[:, :, 3], T[:, :, :3])
        self.assertTrue((local[:, 2] > 0).all())
        pix = local @ K.T
        error = np.linalg.norm(pix[:, :2] / pix[:, 2:] - data["uv"], axis=1)
        self.assertLess(np.median(error), 1)

    def test_sequential(self):
        gate = Confirm(10)
        weak = {"n": 11, "center": [0, 0, 0]}
        self.assertFalse(gate.accept(weak))
        self.assertTrue(gate.accept(weak))
        self.assertFalse(gate.accept({"n": 12, "center": [0, 1, 0]}))
        self.assertFalse(gate.accept({"n": 0}))
        self.assertFalse(gate.accept(weak))
        self.assertTrue(gate.accept({"n": 20, "center": [0, 1, 0]}))


if __name__ == "__main__":
    unittest.main()
