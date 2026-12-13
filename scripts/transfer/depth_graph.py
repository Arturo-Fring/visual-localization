"""Метрические ограничения из пар RGB-D. Границы карт и позы симулятора не нужны."""

import sys
from multiprocessing import Pool

import cv2
import numpy as np
from common import K, key
from mapping import zimage
from scipy.ndimage import median_filter
from workspace import ROOT


def gravity(i):
    # При нулевом крене для пола y cos(p) + z sin(p) равно высоте камеры.
    depth = zimage(folder, i)
    z = depth[205::4, ::4]
    y = (np.arange(205, 360, 4)[:, None] - K[1, 2]) * z / K[1, 1]
    pitch = np.arcsin(
        np.minimum(0.55 / np.maximum(np.hypot(y, z), 1.0e-6), 1)
    ) - np.arctan2(y, z)
    pitch = pitch[(z > 0.3) & (z < 6)]
    hist, bins = np.histogram(pitch, bins=240, range=(-np.pi / 6, np.pi / 6))
    centre = bins[hist.argmax()] + np.pi / 1440
    close = pitch[np.abs(pitch - centre) < np.pi / 720]
    p = np.median(close) if len(close) > 0 else np.nan
    # Для ключевых кадров сохраняем координаты наблюдавшихся особых точек.
    pts, _ = key(i)
    u, v = np.rint(pts).astype(int).T
    dist = depth[v.clip(0, 359), u.clip(0, 479)]
    return (
        p,
        len(close),
        len(pitch),
        np.c_[(pts - K[:2, 2]) / K[0, 0], np.ones(len(pts))] * dist[:, None],
    )


def planar(points, p):
    x, y, z = points.T
    return np.c_[z * np.cos(p) - y * np.sin(p), -x, -y * np.cos(p) - z * np.sin(p)]


def transform(a, b):
    # От b к a. Начальная оценка подобия отсеивает выбросы, итог — только SE(2).
    use = (
        (np.abs(a[:, 2] - b[:, 2]) < 0.09)
        & (a[:, 0] > 0.2)
        & (b[:, 0] > 0.2)
        & (a[:, 0] < 12)
        & (b[:, 0] < 12)
    )
    j = np.flatnonzero(use)
    if len(j) < 4:
        return
    q = a[j, :2]
    r = b[j, :2]
    cv2.setRNGSeed(452)
    mat, mask = cv2.estimateAffinePartial2D(
        r,
        q,
        method=cv2.RANSAC,
        ransacReprojThreshold=0.06,
        maxIters=400,
        confidence=0.999,
        refineIters=0,
    )
    if mat is None or abs(np.linalg.norm(mat[0, :2]) - 1) > 0.12:
        return
    active = mask.ravel() > 0
    for tol in (0.08, 0.05, 0.035):
        if active.sum() < 4:
            return
        x = q[active]
        y = r[active]
        u = x.mean(0)
        v = y.mean(0)
        h = (y - v).T @ (x - u)
        theta = np.arctan2(h[0, 1] - h[1, 0], np.trace(h))
        c, s = np.cos(theta), np.sin(theta)
        rot = np.array([[c, s], [-s, c]])
        t = u - v @ rot
        error = np.linalg.norm(r @ rot + t - q, axis=1)
        active = error < tol
    n = active.sum()
    if n < 4:
        return
    spread = np.linalg.norm(np.std(r[active], axis=0))
    return np.r_[t, theta, n, np.median(error[active]), spread], j[active]


def temporal(i):
    a = key(i)
    b = key(i + 1)
    if min(len(a[1]), len(b[1])) < 2:
        return
    matches = cv2.BFMatcher(crossCheck=True).match(a[1], b[1])
    ids = np.array([[m.queryIdx, m.trainIdx] for m in matches], int)
    if not len(ids):
        return
    solution = transform(points[i][ids[:, 0]], points[i + 1][ids[:, 1]])
    if solution is None:
        return
    return np.r_[i, i + 1, solution[0]]


def pair(k):
    i, j = map(int, k.split("_"))
    ij = raw[k]
    result = transform(points[i][ij[:, 0]], points[j][ij[:, 1]])
    if result is None:
        return
    info, index = result
    if len(index) < 6:
        return
    return np.r_[i, j, info], ij[index]


def run(site):
    global folder, points, raw
    folder = ROOT / "atlas" / site
    n = len(list((folder / "rgb").glob("?????.png")))
    out = folder / "metric"
    out.mkdir(exist_ok=True)
    file = out / "backproject.npz"
    if not file.exists():
        with Pool(6) as pool:
            rows = pool.map(gravity, range(n))
        tilt, count, total, xyz = zip(*rows, strict=True)
        pitch = np.array(tilt)
        ok = np.asarray(count) > np.maximum(np.asarray(total) * 0.04, 30)
        pitch = np.interp(np.arange(n), np.flatnonzero(ok), pitch[ok])
        pitch = median_filter(pitch, 3)
        print(
            site,
            n,
            ok.sum(),
            np.percentile(np.degrees(pitch), [0, 25, 50, 75, 100]),
            flush=True,
        )
        np.savez(
            file,
            pitch=pitch,
            ok=ok,
            offset=np.cumsum([0, *map(len, xyz)]),
            xyz=np.vstack(xyz),
        )
    data = dict(np.load(file))
    points = [
        planar(data["xyz"][a:b], p)
        for a, b, p in zip(
            data["offset"][:-1], data["offset"][1:], data["pitch"], strict=True
        )
    ]
    raw = dict(np.load(folder / "loops/matches.npz"))
    with Pool(6) as pool:
        seq = [v for v in pool.map(temporal, range(n - 1)) if v is not None]
        loops = [
            v for v in pool.map(pair, [k for k in raw if k != "ids"]) if v is not None
        ]
    edges = np.vstack(seq + [v[0] for v in loops])
    np.savez(
        out / "measured.npz",
        edges=edges,
        nseq=len(seq),
        **{str(i): v[1] for i, v in enumerate(loops)},
    )
    print(
        site,
        len(seq),
        len(loops),
        np.percentile(np.linalg.norm(edges[: len(seq), 2:4], axis=1), [5, 50, 95]),
        flush=True,
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for name in sys.argv[1:]:
        import common

        common.D = ROOT / "atlas" / name
        run(name)
