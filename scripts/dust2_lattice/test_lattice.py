"""Синтетические проверки причинности и группировки, без загрузки карт."""

import unittest

import numpy as np
from cadence import keep
from diagnose import intervals
from inference import columns, decide, posterior
from paths_model import messages
from reliability import Risk
from sequence_graph import SOURCES, schedule


class TestLattice(unittest.TestCase):
    def test_schedule(self):
        for split, tags in SOURCES.items():
            items = [frame for clip in schedule(split) for frame in clip]
            self.assertCountEqual(items, [(s, i) for s in tags for i in range(1200)])

    def test_map_and_place(self):
        m = np.zeros((1, 4, 11))
        m[0, :, 1] = [0, 1, 1, 0]
        m[0, :, 4] = [5, 5, 5, 6]
        j, p = decide(m, np.array([[0.4, 0.28, 0.22, 0.07]]))
        self.assertEqual(j[0], 1)
        self.assertAlmostEqual(p[0], 0.5)

    def test_empty_frame(self):
        m = np.zeros((2, 4, 11))
        m[0, 0, 0] = 16
        x = np.ones((2, 4, 29))
        dim = len(columns("flow"))
        model = np.array([np.zeros(dim), np.ones(dim), np.zeros(dim)])
        w, null = posterior(x, m, "flow", model)
        np.testing.assert_allclose(null, [0.5, 1])
        np.testing.assert_allclose(null + w.sum(1), 1)
        self.assertEqual(decide(m, w)[1][1], 0)

    def test_time_and_reset(self):
        m = np.zeros((152, 1, 11))
        m[:, :, 0] = 30
        m[1, :, 2] = 0.1
        dt = np.full(len(m), 0.2)
        w = np.ones((len(m), 1))
        a = messages(m, dt, w)
        np.testing.assert_allclose(a[150], 0)
        self.assertAlmostEqual(a[1, 0, 0], np.exp(-0.5))
        dt[1] = 0.4
        self.assertGreater(messages(m, dt, w)[1, 0, 0], a[1, 0, 0])
        m[1, :, 1] = 1
        self.assertEqual(messages(m, dt, w)[1, 0, 0], 0)
        np.testing.assert_array_equal(
            messages(m[:4], dt[:4], w[:4]), messages(m, dt, w)[:4]
        )

    def test_risk(self):
        x = np.zeros((1, 29))
        m = np.zeros((1, 11))
        rf = Risk("soft")

        def step(dt):
            return rf.step(x, m, np.array([0.7]), 0, dt)

        np.testing.assert_array_equal(step(0.1)[-9:], np.zeros(9))
        np.testing.assert_allclose(step(0.1)[-9:-6], [0.7, 0.7, 0.7])
        with self.assertRaises(ValueError):
            step(0.0)

    def test_gaps(self):
        np.testing.assert_array_equal(keep([0.08, 0.12, 0.08, 0.32], 0.2), [0, 2, 3])
        self.assertEqual(
            intervals(
                np.array([1, 0, 1, 1], bool),
                np.array([1, 0, 0, 0], bool),
                np.full(4, 0.2),
                np.array([0, 0, 0, 1], bool),
            ),
            [[0, 0, None], [2, 3, 0.2]],
        )


if __name__ == "__main__":
    unittest.main()
