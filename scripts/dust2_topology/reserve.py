"""Последний контроль. Независимые полосы и повороты без подбора по результату."""

import numpy as np
from common import D
from frame import H, Map
from regions import RasterGraph
from scipy import ndimage as nd
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


def plan():
    rng = np.random.default_rng(13217)
    m = Map()
    b = np.load(H / "eval/physical.npz")
    gt = m.xy @ b["rot"] * b["scale"] + b["translation"]
    q = np.load(H / "eval/offset.npy").reshape(-1, 5)
    d = cKDTree(np.load(D / "eval/plan.npz")["poses"][:, :2]).query(gt)[0]
    mask = (
        (b["code"] == 4)
        & (d >= 0.4)
        & (d <= 2.5)
        & (cKDTree(q[:, :2]).query(gt)[0] >= 0.18)
    )
    l, _ = nd.label(mask)
    runs = []
    for j, key in enumerate(np.argsort(np.bincount(l[mask]))[::-1][:6]):
        grid = RasterGraph(l == key)
        current = rng.integers(len(grid.ij))
        path = [grid.ij[current]]
        while len(path) < 150:
            ds = dijkstra(grid.graph, indices=current)
            end = rng.choice(np.flatnonzero(ds >= np.quantile(ds, 0.75)))
            path.extend(grid.path(current, end)[1:])
            current = end
        ij = np.array(path[:150])
        xy = gt[tuple(ij.T)]
        k = np.arange(150)
        z = b["floor"][tuple(ij.T)] + 0.55 + 0.04 * np.cos(0.047 * k + j)
        yaw = (
            rng.uniform(-np.pi, np.pi)
            + (-1) ** j * 0.038 * k
            + 0.49 * np.sin(0.107 * k)
        )
        pitch = np.deg2rad(4 + 10 * np.cos(0.08 * k + j))
        runs.append(np.c_[xy, z, yaw, pitch])
    runs = np.array(runs)
    assert (
        np.isfinite(runs).all() and len(np.unique(runs.reshape(-1, 5), axis=0)) == 900
    )
    dest = H / "eval/reserve.npy"
    if dest.exists():
        np.testing.assert_array_equal(np.load(dest), runs)
    else:
        np.save(dest, runs)
    print(H, len(np.unique(runs.reshape(-1, 5)[:, :2], axis=0)))


if __name__ == "__main__":
    plan()
