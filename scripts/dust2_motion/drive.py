"""Новые непрерывные проходы в симуляторе. Только генерация и независимая оценка."""

import itertools
import sys
from pathlib import Path

import numpy as np

D = Path(".lab/dust2/motion")


def plan():
    from evaluate import m
    from evaluate import vertices as x
    from scipy.sparse.csgraph import connected_components, shortest_path

    path = np.load(D / "eval/path.npy")
    used = {tuple(sorted(v)) for v in itertools.pairwise(path)}
    a = np.zeros((len(x), len(x)))
    for u, v in m["edges"]:
        if (
            tuple(sorted((u, v))) not in used
            and x[[u, v], 0].max() <= 5.7
            and x[[u, v], 1].max() <= 2
        ):
            a[u, v] = a[v, u] = np.linalg.norm(x[u] - x[v])
    _, lab = connected_components(a)
    for k, i in enumerate(np.argsort(-np.bincount(lab))[:2]):
        ids = np.where(lab == i)[0]
        dist, prev = shortest_path(a[np.ix_(ids, ids)], return_predecessors=True)
        u, v = np.unravel_index(dist.argmax(), dist.shape)
        route = [v]
        while v != u:
            v = prev[u, v]
            route.append(v)
        for j in [0, 1]:
            run = 2 * k + j
            route = route[::-1]
            coords = x[ids[route]]
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(coords, axis=0), axis=1))]
            t = np.arange(0.047, s[-1], 0.1)

            def interp(d, t=t, s=s, coords=coords):
                return np.array([np.interp(t + d, s, c) for c in coords.T]).T

            direction = interp(1.25) - interp(-1.25)
            yaw = np.unwrap(np.arctan2(direction[:, 1], direction[:, 0]))
            w = np.hanning(31)
            yaw = np.convolve(
                np.pad(yaw, 15, mode="edge"), w / w.sum(), "valid"
            ) + 0.44 * np.sin(0.72 * t + run)
            p = interp(0)
            p[:, 2] += 0.51 + 0.075 * j
            np.savez(
                D / "eval" / f"pass{run}.npz",
                route=ids[route],
                poses=np.c_[p, yaw, np.deg2rad(4 + 5 * np.sin(t * 0.57 + run))],
            )
            print(run, len(t), s[-1])


def capture():
    import cv2
    from raster import Raster, optical

    cam = Raster()
    for k in range(4):
        folder = D / f"pass{k}"
        folder.mkdir(exist_ok=True)
        for i, p in enumerate(np.load(D / "eval" / f"pass{k}.npz")["poses"]):
            f = folder / f"{i:05}.png"
            if f.exists():
                continue
            rgb, _ = cam.capture(p[:3], optical(*p[3:]), False)
            assert cv2.imwrite(str(f), rgb[:, :, ::-1])


if __name__ == "__main__":
    {"plan": plan, "capture": capture}[sys.argv[1]]()
