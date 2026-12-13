"""Подготовка маршрута камеры для симулятора. Служебные позы доступны только оценщику."""

import itertools
import sys
from pathlib import Path

import numpy as np
from regions import RasterGraph, component
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

ROOT = Path(".lab/transfer")


def domain(site):
    nav = dict(np.load(ROOT / site / "nav.npz"))
    x, y = np.indices(nav["d"].shape) * nav["step"] + nav["origin"][:, None, None]
    free = component(nav["d"] >= 0.45)
    if site == "office":
        free &= (x <= 8) & (x >= -23) & (y <= -21)
    return nav, component(free)


def plan(site):
    nav, mask = domain(site)
    # Сетка маршрута 10 см. Держим запас до стен при выборе кратчайшего пути.
    dist = nav["d"][::2, ::2]
    grid = RasterGraph(
        component(mask[::2, ::2]), 1 + (0.5 / np.maximum(dist, 0.45)) ** 2
    )
    root = dist[tuple(grid.ij.T)].argmax()
    size = 3.4 if site == "office" else 1.65
    nodes = grid.cover([root], radius=size)[0]
    cost = dijkstra(grid.graph, indices=nodes)[:, nodes]
    order = [0]
    unused = set(range(1, len(nodes)))
    while unused:
        j = min(unused, key=lambda k: cost[order[-1], k])
        order.append(j)
        unused.remove(j)
    order.append(0)
    # Развороты подцепочек устраняют лишние пересечения цикла.
    while True:
        best = 0
        for i in range(len(order) - 2):
            for j in range(i + 2, len(order) - 1):
                a, b = order[i : i + 2]
                c, d = order[j : j + 2]
                gain = cost[a, b] + cost[c, d] - cost[a, c] - cost[b, d]
                if gain > best + 1.0e-6:
                    best = gain
                    lo = i + 1
                    hi = j + 1
        if not best:
            break
        order[lo:hi] = order[lo:hi][::-1]
    path = np.vstack(
        [
            np.asarray(grid.path(nodes[a], nodes[b]))[:-1]
            for a, b in itertools.pairwise(order)
        ]
    )
    xy = nav["origin"] + path * 0.1
    # Скругление только если остаётся опора для робота.
    smooth = gaussian_filter1d(xy, 2, axis=0, mode="wrap")
    ij = np.rint((smooth - nav["origin"]) / 0.05).astype(int)
    ok = nav["d"][tuple(ij.T)] >= 0.45
    xy[ok] = smooth[ok]
    arc = np.r_[
        0, np.cumsum(np.linalg.norm(np.diff(np.vstack([xy, xy[0]]), axis=0), axis=1))
    ]
    length = arc[-1]
    spacing = 0.24 if site == "office" else 0.145
    n = int(np.ceil(length / spacing))
    frames = []
    for run in range(2):
        t = (np.arange(n) + 0.5 * run) * length / n

        def at(delta, t=t, run=run):
            q = ((1 - 2 * run) * (t + delta)) % length
            return np.array([np.interp(q, arc, np.r_[p, p[0]]) for p in xy.T]).T

        p = at(0)
        vec = at(1) - at(-1)
        yaw = np.unwrap(np.arctan2(vec[:, 1], vec[:, 0]))
        yaw = gaussian_filter1d(yaw, 2.4) + 0.48 * np.sin(t * 0.85 + run)
        pitch = np.deg2rad(3 + 5 * np.sin(t * 0.61 + run))
        frames.append(np.c_[p, np.full(n, nav["z"] + 0.55), yaw, pitch])
    poses = np.vstack(frames)
    out = ROOT / "atlas" / site
    (out / "eval").mkdir(exist_ok=True, parents=True)
    file = out / "eval" / "survey.npy"
    if file.exists():
        np.testing.assert_array_equal(np.load(file), poses)
    np.save(file, poses)
    np.save(out / "K.npy", np.load(".lab/dust2/motion/K.npy"))
    print(
        site,
        len(nodes),
        len(poses),
        round(length, 1),
        "м за проход",
        round(mask.sum() * 0.0025, 1),
        "м²",
        np.percentile(
            cKDTree(poses[:, :2]).query(np.argwhere(mask) * 0.05 + nav["origin"])[0],
            [50, 95, 100],
        ),
    )


if __name__ == "__main__":
    plan(sys.argv[1])
