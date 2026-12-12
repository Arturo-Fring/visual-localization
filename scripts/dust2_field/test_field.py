"""Проверки выбора пар, причинности, сброса и раздельных банков без GPU."""

import unittest
from types import SimpleNamespace

import numpy as np
from causal import Causal
from field_data import rotations
from forecast import BINS, polar
from strategy import select


class FieldTest(unittest.TestCase):
    def test_audit_keys(self):
        from field_data import BASE, EXTENDED, REPEAT
        from validation import audit_key

        current = BASE.with_name("field-stream") / "vault"
        folders = [
            r / "vault" / "probes" for r in (BASE, REPEAT, EXTENDED, current.parent)
        ]
        self.assertEqual(
            [audit_key(f, current) for f in folders],
            ["first_probes", "second_probes", "third_probes", "probes"],
        )

    def test_exact_greedy(self):
        for seed in range(10):
            rng = np.random.default_rng(seed)
            x = rng.random((64, 45))
            prior = rng.random(45)
            actions, gains = select(x, prior, 8)
            self.assertEqual(len(set(actions // 8)), 8)
            self.assertTrue(np.all(np.diff(gains) <= 1e-10))
            y = prior.copy()
            for a, g in zip(actions, gains, strict=True):
                values = np.maximum(x - y, 0).sum(axis=1)
                self.assertEqual(a, values.argmax())
                self.assertAlmostEqual(g, values[a])
                y = np.maximum(y, x[a])
                x[a // 8 * 8 : a // 8 * 8 + 8] = 0
            self.assertAlmostEqual(sum(gains), (y - prior).sum())

    def test_invalid_budget(self):
        with self.assertRaises(ValueError):
            select(np.ones((8, 3)), np.zeros(3), 2)

    def test_orientation(self):
        r = rotations(np.array([0, np.pi / 2]), np.zeros(2))
        np.testing.assert_allclose(r[:, :, 2], [[1, 0, 0], [0, 1, 0]], atol=1e-8)
        np.testing.assert_allclose(np.linalg.det(r), 1)

    def test_polar(self):
        m = np.array([[2.0, 0, 0], [4.0, 0, 0]])
        f = polar(np.zeros(3), (m, np.array([4, 3]), np.zeros((2, 5, 3))), np.arange(2))
        np.testing.assert_allclose(f[0, :3], [2, 1, 1])
        np.testing.assert_allclose(f[0], f[-1])
        self.assertEqual(f[BINS // 2, 0], 0)

    def setUp(self):
        self.map = SimpleNamespace(
            m=SimpleNamespace(metric=np.array),
            place=lambda p: int(p[0] >= 1),
            transition=np.eye(2),
        )
        self.base = {"center": [0.3, 0, 0], "n": 10}
        self.reserve = {"center": [0.5, 0, 0], "n": 14}
        self.far = {"center": [3, 0, 0], "n": 10}
        self.miss = {"n": 0}

    def test_anchor(self):
        track = Causal(self.map, {}, "anchored")
        self.assertIsNone(track.step(self.miss, self.reserve))
        track.step(self.base)
        for _ in range(3):
            np.testing.assert_equal(track.step(self.miss, self.reserve), [0.5, 0])
        self.assertIsNone(track.step(self.miss, self.reserve))
        track.step(self.base)
        track.reset()
        self.assertIsNone(track.step(self.miss, self.reserve))

    def test_equal_windows(self):
        for mode in ("graph", "short", "veto_graph", "veto_short"):
            t = Causal(self.map, {}, mode)
            np.testing.assert_equal(t.step(self.base, self.reserve), [0.3, 0])
            first = t.step(self.far)
            if mode.startswith("veto"):
                self.assertIsNone(first)
            else:
                np.testing.assert_equal(first, [0.3, 0])
            np.testing.assert_equal(t.step(self.far), [3, 0])

    def test_parent(self):
        t = Causal(self.map, {"g": np.array([0, 0])}, "g")
        t.step(self.base)
        np.testing.assert_equal(t.step(self.far), [3, 0])

    def test_missing(self):
        t = Causal(self.map, {}, "short")
        t.step(self.base)
        for _ in range(3):
            np.testing.assert_equal(t.step(self.miss), [0.3, 0])
        self.assertIsNone(t.step(self.miss))


if __name__ == "__main__":
    unittest.main()
