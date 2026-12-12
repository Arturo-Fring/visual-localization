"""Стресс-тест по отдельным непересекающимся с обследованием полосам."""

import numpy as np
from common import D
from frame import H, Map
from regions import RasterGraph
from scipy import ndimage as nd
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


def plan():
    m = Map()
    b = np.load(H / "eval/physical.npz")
    gt = m.xy @ b["rot"] * b["scale"] + b["translation"]
    a = np.load(D / "eval/plan.npz")
    dist = cKDTree(a["poses"][:, :2]).query(gt)[0]
    free = (b["code"] == 4) & (dist >= 0.50) & (dist <= 2)
    l, n = nd.label(free)
    largest = np.argsort(np.bincount(l[free]))[::-1][:4]
    assert len(largest) == 4
    runs = []
    for j, key in enumerate(largest):
        grid = RasterGraph(l == key)
        s = dijkstra(grid.graph, indices=0).argmax()
        t = dijkstra(grid.graph, indices=s).argmax()
        path = grid.path(s, t)
        assert len(path) > 10
        idx = np.r_[np.arange(len(path)), np.arange(len(path) - 2, 0, -1)]
        chosen = path[np.resize(idx, 150)]
        xy = gt[tuple(chosen.T)]
        z = b["floor"][tuple(chosen.T)]
        k = np.arange(150)
        assert np.isfinite(z).all()
        d = np.gradient(nd.gaussian_filter1d(xy, 3, axis=0), axis=0)
        theta = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        yaw = (
            nd.gaussian_filter1d(theta, 5)
            + j * np.pi / 2
            + 0.63 * np.sin(k * 0.081 + j)
        )
        runs.append(
            np.c_[
                xy, z + 0.5 + 0.032 * j, yaw, np.deg2rad(3 + 8 * np.sin(k * 0.13 + j))
            ]
        )
    data = np.array(runs)
    assert len(np.unique(data.reshape(-1, 5), axis=0)) == 600
    f = H / "eval/offset.npy"
    if f.exists():
        np.testing.assert_array_equal(data, np.load(f))
    else:
        np.save(f, data)
    print(H, data.shape)


if __name__ == "__main__":
    plan()
