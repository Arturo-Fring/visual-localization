"""Независимые проходы с длительным движением у внешней границы Office."""

import numpy as np
from evaluate_transfer import alignment
from regions import RasterGraph, component
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from workspace import ROOT


def plan():
    nav = np.load(ROOT / "office/nav.npz")
    r, t, _ = alignment(ROOT / "metric", "office")
    h = ROOT / "metric/topology/office"
    f = np.load(h / "frame.npz")
    inside = np.argwhere(np.load(h / "regions.npz")["labels"] >= 0) * 0.1 + f["origin"]
    free = component(nav["d"][::2, ::2] >= 0.45)
    grid = RasterGraph(free)
    xy = grid.ij * 0.1 + nav["origin"]
    d = cKDTree(inside).query((xy - t) @ r.T)[0]
    survey = np.load(ROOT / "atlas/office/eval/survey.npy")[:, :2]
    near = cKDTree(survey)
    rng = np.random.default_rng(749965)
    poses = []
    intervals = []
    used = []
    for run in range(10):
        choices = np.flatnonzero((d > 0.15) & (d < 1.5))
        i = (
            int(rng.choice(choices))
            if not used
            else choices[cKDTree(used).query(xy[choices])[0].argmax()]
        )
        used.append(xy[i])
        dist = dijkstra(grid.graph, indices=i)
        # Камера идёт вдоль границы, затем пересекает её внутрь или наружу.
        outer = np.flatnonzero((d > 0.15) & (d < 2) & (dist > 2) & (dist < 5))
        if not len(outer):
            outer = np.flatnonzero((dist > 1) & (dist < 2))
        a = rng.choice(outer)
        b = rng.choice(np.flatnonzero((dist > 4) & (dist < 6) & (d < 0.01)))
        path = np.vstack([grid.path(a, i)[:-1], grid.path(i, b)])
        if run % 2:
            path = path[::-1]
        dt = rng.choice([0.08, 0.12, 0.20, 0.32], 120)
        dt[15::37] = 0.65
        time = np.cumsum(dt)
        steps = np.minimum(
            np.rint((time - time[0]) * 0.30 / 0.1).astype(int), len(path) - 1
        )
        loc = (
            np.array(path)[steps] * 0.1
            + nav["origin"]
            + rng.uniform(-0.012, 0.012, size=2)
        )
        direction = survey[near.query(xy[i])[1]] - xy[i]
        yaw = np.arctan2(direction[1], direction[0]) + 0.9 * np.sin(0.43 * time + run)
        poses.append(
            np.c_[
                loc,
                nav["z"] + 0.55 + 0.05 * np.cos(0.53 * time + run),
                yaw,
                0.14 * np.sin(0.39 * time),
            ]
        )
        intervals.append(dt)
    out = ROOT / "frontier/office"
    (out / "eval").mkdir(parents=True, exist_ok=True)
    file = out / "eval/poses.npy"
    if file.exists():
        np.testing.assert_array_equal(np.load(file), np.vstack(poses))
    np.save(file, np.vstack(poses))
    np.save(out / "dt.npy", np.concatenate(intervals))


if __name__ == "__main__":
    plan()
