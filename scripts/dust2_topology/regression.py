"""Малые воспроизводимые случаи. Без сцен, GPU и обученных весов."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from accuracy import metrics, support
from cache_guard import Artifact, digest, numbered, signature
from geometry_eval import borders
from paths import route, routes
from regions import RasterGraph, adjacency, hierarchy
from scipy.spatial import cKDTree
from sweep_check import checked_sweep
from tracker import Tracker, replay


class GridTests(unittest.TestCase):
    def test_no_wrap(self):
        for mask in [
            np.array([[True, False, True]]),
            np.array([[True], [False], [True]]),
        ]:
            grid = RasterGraph(mask)
            with self.assertRaises(ValueError):
                grid.path(0, 1)
            labels = grid.index
            self.assertEqual(adjacency(labels, mask), [])
            self.assertEqual(borders(labels, np.full(labels.shape, 4))["perimeter"], 0)

    def test_singleton(self):
        grid = RasterGraph(np.ones((1, 1), bool))
        self.assertEqual(grid.graph.nnz, 0)
        self.assertEqual(grid.path(0, 0).tolist(), [[0, 0]])

    def test_short_axis(self):
        grid = RasterGraph(np.ones((2, 1), bool))
        self.assertAlmostEqual(grid.graph[0, 1], 0.1)

    def test_small_region(self):
        mask = np.pad(np.ones((1, 1), bool), 1)
        labels, centers, parents, *_ = hierarchy(mask)
        self.assertEqual(labels[1, 1], 0)
        self.assertEqual(parents[1, 1], 0)
        self.assertEqual(centers.tolist(), [[1, 1]])

    def test_unpadded_edges(self):
        from regions import persistence

        radius, _, _ = persistence(np.ones((3, 3), bool))
        self.assertAlmostEqual(radius.max(), 0.2)
        self.assertAlmostEqual(radius.min(), 0.1)

    def test_seeds_not_mutated(self):
        grid = RasterGraph(np.ones((1, 3), bool))
        seeds = [0]
        self.assertEqual(len(grid.cover(seeds, n=2)[0]), 2)
        self.assertEqual(seeds, [0])
        with self.assertRaises(ValueError):
            grid.cover(seeds, n=4)

    def test_one_crossing(self):
        from regions import crossing

        # Прямой путь по строке с индексом 1 проходит A→B→A→B.
        states = np.array([[0, 1, 0, 1], [0, 1, 0, 1], [0, 0, 0, 1], [-1, -1, -1, 1]])
        # Соединим обе части B, сохранив связность A.
        states = np.vstack([[1, 1, 1, 1], states])
        link = crossing(states, np.ones_like(states, float), [(1, 0), (1, 3)], 0, 1)
        p = np.array(link["path"])
        changes = np.flatnonzero(np.diff(states[tuple(p.T)]))
        self.assertEqual(len(changes), 1)
        self.assertEqual(p[changes[0]].tolist(), link["portal"])
        self.assertEqual(link["length"], 0.5)
        self.assertAlmostEqual(link["cost"], link["length"])


class DummyMap:
    def __init__(self):
        self.m = self
        self.snap = cKDTree([[0, 0], [1, 0]])
        self.transition = np.eye(2)

    def metric(self, x):
        return np.asarray(x, dtype=float)

    def place(self, xy):
        return self.snap.query(xy)[1]


def observation(x):
    return {"n": 15, "center": [x, 0, 0]}


class TrackerTests(unittest.TestCase):
    def setUp(self):
        self.model = DummyMap()
        self.miss = {"n": 0}

    def test_expiry(self):
        t = Tracker(self.model, "speed")
        t.step(observation(0))
        for age in range(1, 4):
            self.assertEqual(t.step(self.miss)[0], 0)
            self.assertEqual((t.age, t.inliers), (age, 0))
        self.assertIsNone(t.step(self.miss))

    def test_graph(self):
        t = Tracker(self.model, "graph")
        t.step(observation(0))
        self.assertEqual(t.step(observation(1))[0], 0)
        self.assertEqual(t.step(observation(1))[0], 1)

    def test_stream_and_passes(self):
        rows = [observation(0)] * 150 + [self.miss]
        self.assertTrue(np.isnan(replay(self.model, rows, "speed")[-1]).all())
        self.assertEqual(replay(self.model, rows, "speed", pass_length=None)[-1, 0], 0)

    def test_confirm(self):
        t = Tracker(self.model, "confirmed")
        self.assertIsNone(t.step(self.miss, observation(0.1)))
        self.assertIsNone(t.step(self.miss, observation(1)))
        self.assertAlmostEqual(t.step(self.miss, observation(0.9))[0], 0.9)
        self.assertEqual(t.source, "directed")
        self.assertAlmostEqual(t.step(observation(0.85), observation(0.8))[0], 0.85)
        self.assertEqual(t.source, "base")
        t.reset()
        self.assertIsNone(t.step(self.miss, observation(0.8)))

    def test_cold(self):
        t = Tracker(self.model, "cold")
        self.assertIsNone(t.step(observation(0)))
        self.assertIsNone(t.step(observation(1)))
        self.assertEqual(t.step(observation(0.8))[0], 0.8)
        self.assertEqual(t.step(observation(3))[0], 0.8)

    def test_reject_invalid(self):
        t = Tracker(self.model, "single")
        self.assertIsNone(t.step(observation(np.nan)))
        with self.assertRaises(ValueError):
            replay(self.model, [observation(0)], "confirmed", [])

    def test_support_uses_physical_meters(self):
        x = np.array([[0, 0], [0.22, 0], [0.3, 0], [0, 0]])
        y = np.array([[0.23, 0], [0.1, 0], [0.1, 0], [np.nan, np.nan]])
        self.assertEqual(support(self.model, x, y, 1.2), ([2, 2, 0, 2], [2, 2]))

    def test_full_rejection(self):
        x = np.zeros((150, 2))
        r = metrics(self.model, x, np.full_like(x, np.nan), 1.0)
        self.assertEqual(r["correct"], 0)
        self.assertIsNone(r["median"])
        json.dumps(r, allow_nan=False)
        with self.assertRaises(ValueError):
            metrics(self.model, x, x[:1], 1.0)


class DataTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_cache(self):
        image = self.root / "00000.png"
        image.write_bytes(b"first")
        result = self.root / "out.npy"
        cache = Artifact(result, signature([image], 1))
        result.write_bytes(b"features")
        self.assertFalse(cache.current())
        cache.commit()
        self.assertTrue(cache.current())
        self.assertFalse(Artifact(result, signature([image], 2)).current())
        image.write_bytes(b"other")
        self.assertFalse(Artifact(result, signature([image], 1)).current())
        result.write_bytes(b"partial")
        self.assertFalse(cache.current())
        with self.assertRaises(ValueError):
            numbered(self.root, 2)

    def test_stale_sweep(self):
        p = self.root / "graph.json"
        ev = self.root / "eval"
        ev.mkdir()
        p.write_text(json.dumps({"links": [{"a": 0, "b": 1}]}))
        (ev / "graph_hashes.json").write_text(json.dumps({"graph": digest(p)}))
        (ev / "sweep.json").write_text('[[0,1,"clear"]]')
        self.assertEqual(checked_sweep(self.root), {(0, 1): "clear"})
        p.write_text(
            json.dumps({"links": [{"a": 0, "b": 1, "path": [[0, 0], [0, 1]]}]})
        )
        with self.assertRaises(ValueError):
            checked_sweep(self.root)

    def test_disconnected_route(self):
        p = self.root / "graph.json"
        p.write_text(
            json.dumps(
                {
                    "parts": [4, 5, 6],
                    "representatives": [[0, 0], [0, 1], [2, 2]],
                    "links": [{"a": 0, "b": 1, "path": [[0, 0], [0, 1]], "cost": 0.1}],
                }
            )
        )
        with patch("paths.H", self.root):
            g = routes()
            self.assertEqual(route(1, 0, g)["ij"], [[0, 1], [0, 0]])
            self.assertEqual(route(0, 0, g)["cost"], 0)
            for x in (2, -1, 3):
                with self.assertRaises(ValueError):
                    route(0, x, g)


if __name__ == "__main__":
    unittest.main()
