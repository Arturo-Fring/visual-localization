"""Длинные хорды вдоль стен. Согласие по глубине определяется только на взаимно видимых пикселях."""

import sys
import time
from multiprocessing import Pool

import numpy as np
from depth_graph import planar
from mapping import zimage
from room_data import ROOT, link


def scan(i):
    z = zimage(folder, i)
    # Внутри плитки берём медиану валидных наблюдений, затем проверяем хорды в двух масштабах.
    tiles = z.reshape(45, 8, 60, 8).transpose(0, 2, 1, 3).reshape(45, 60, 64)
    tiles[tiles == 0] = np.inf
    n = (tiles < np.inf).sum(2)
    d = np.take_along_axis(np.sort(tiles), n[:, :, None] // 2, axis=2)[:, :, 0]
    d[(n < 32) | (d > 14)] = 0
    points = planar((rays * d[:, :, None]).reshape(-1, 3), pitch[i]).reshape(45, 60, 3)
    vector = 0j
    for step in (3, 6):
        a, b, c = [
            points[:-step, (step if k == 1 else 0) : (None if k == 1 else -step)]
            if k != 2
            else points[step:, :-step]
            for k in range(3)
        ]
        dx, dy = b - a, c - a
        normal = np.cross(dx, dy)
        area = np.linalg.norm(normal, axis=2)
        ok = (
            (np.abs(normal[:, :, 2]) < area * 0.1)
            & (a[:, :, 0] > 0.25)
            & (b[:, :, 0] > 0.25)
            & (c[:, :, 0] > 0.25)
        )
        # Не склеиваем разные поверхности на границе проёма.
        ok &= (
            np.maximum(abs(dx[:, :, 0]), abs(dy[:, :, 0]))
            < a[:, :, 0] * step * 8 * 2 / K[0, 0]
        )
        ph = normal[:, :, 0][ok] + 1j * normal[:, :, 1][ok]
        vector += np.sum((ph / abs(ph)) ** 4)
    return points.reshape(-1, 3).astype("f"), vector, d.ravel()


def compare(k):
    u, v, x, y, a = edges[k, :5]
    i, j = int(u), int(v)
    c, s = np.cos(a), np.sin(a)
    rot = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])

    def hits(index, other, transformed):
        xn, yn, zn = transformed.T
        cp, sp = np.cos(pitch[index]), np.sin(pitch[index])
        z = xn * cp - zn * sp
        f = K[0, 0] / np.maximum(0.05, z)
        col = np.rint((-yn * f + K[0, 2] - 3.5) / 8).astype(int)
        row = np.rint(((-zn * cp - xn * sp) * f + K[1, 2] - 3.5) / 8).astype(int)
        ok = (
            (z > 0.2)
            & (z < 14)
            & (col >= 0)
            & (col < 60)
            & (row >= 0)
            & (row < 45)
            & (depth[other] > 0)
        )
        ref = depth[index, row[ok] * 60 + col[ok]]
        # Дисперсия дальности растёт квадратично с Z, погрешность одного пикселя диспаратности.
        tol = 0.035 + z[ok] * 8 / K[0, 0] + z[ok] ** 2 / (K[0, 0] * 0.2)
        visible = (ref > 0) & (ref >= z[ok] - tol)
        return np.array([np.sum(visible & (abs(ref - z[ok]) < tol)), visible.sum()])

    return hits(i, j, points[j] @ rot + [x, y, 0]) + hits(
        j, i, (points[i] - [x, y, 0]) @ rot.T
    )


def run(mode, site):
    global folder, pitch, points, edges, depth, K, rays
    folder = ROOT / mode / "atlas" / site
    p = folder / "metric"
    dest = ROOT / (mode + "_planes") / "atlas" / site
    out = dest / "metric"
    out.mkdir(exist_ok=True, parents=True)
    for k in ("depth", "rgb", "K.npy", "keys", "loops", "appearance.npz"):
        link(dest / k, folder / k)
    for f in ("measured.npz", "backproject.npz"):
        link(out / f, p / f)
    K = np.load(folder / "K.npy")
    pitch = np.load(p / "backproject.npz")["pitch"]
    edges = np.load(p / "measured.npz")["edges"]
    y, x = np.mgrid[3.5:360:8, 3.5:480:8]
    rays = np.stack([x, y, np.ones_like(x)], 2) @ np.linalg.inv(K).T
    with Pool(3) as pool:
        points, walls, depth = map(
            np.array, zip(*pool.map(scan, range(len(pitch))), strict=True)
        )
    with Pool(3) as pool:
        stats = np.array(pool.map(compare, range(len(edges))))
    np.savez(out / "verify.npz", stats=stats, walls=walls)
    print(mode, site, len(stats), flush=True)


if __name__ == "__main__":
    t = time.monotonic()
    run(*sys.argv[1:])
    print(time.monotonic() - t)
