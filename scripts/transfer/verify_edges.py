"""Проверка соответствия по глубине вне набора SIFT. Ориентация стен по нормалям."""

import sys
from multiprocessing import Pool

import numpy as np
from common import K
from depth_graph import planar
from mapping import zimage
from workspace import ROOT


def scan(i):
    z = zimage(folder, i)
    y, x = np.mgrid[4:360:8, 4:480:8]
    points = planar(
        np.stack(
            [(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones_like(x)], 2
        ).reshape(-1, 3)
        * z[4::8, 4::8].reshape(-1, 1),
        pitch[i],
    )
    grid = points.reshape(*x.shape, 3)
    dx = grid[:-1, 1:] - grid[:-1, :-1]
    dy = grid[1:, :-1] - grid[:-1, :-1]
    normal = np.cross(dx, dy)
    length = np.linalg.norm(normal, axis=2)
    ok = (
        (np.abs(normal[:, :, 2]) < length * 0.05)
        & (length > 1e-6)
        & (grid[:-1, :-1, 0] < 14)
    )
    value = np.exp(4j * np.arctan2(normal[:, :, 1][ok], normal[:, :, 0][ok]))
    return points.astype("f"), value.sum()


def compare(k):
    a = edges[k]
    i, j = map(int, a[:2])
    c, s = np.cos(a[4]), np.sin(a[4])
    rot = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    x = points[j] @ rot + np.r_[a[2:4], 0]

    def agree(i, x):
        cp, sp = np.cos(pitch[i]), np.sin(pitch[i])
        z = x[:, 0] * cp - x[:, 2] * sp
        u = np.rint(
            (-x[:, 1] * K[0, 0] / np.maximum(0.05, z) + K[0, 2] - 4) / 8
        ).astype(int)
        v = np.rint(
            (
                (-x[:, 2] * cp - x[:, 0] * sp) * K[1, 1] / np.maximum(0.05, z)
                + K[1, 2]
                - 4
            )
            / 8
        ).astype(int)
        valid = (z > 0.2) & (z < 14) & (u >= 0) & (u < 60) & (v >= 0) & (v < 45)
        error = np.abs(z[valid] - depths[i, v[valid] * 60 + u[valid]])
        return np.sum(error < 0.035 + z[valid] * 8 / K[0, 0]), valid.sum()

    n, t = agree(i, x)
    b, d = agree(j, (points[i] - np.r_[a[2:4], 0]) @ rot.T)
    return n + b, t + d


def run(site):
    global folder, pitch, points, edges, depths
    folder = ROOT / "atlas" / site
    p = folder / "metric"
    pitch = np.load(p / "backproject.npz")["pitch"]
    edges = np.load(p / "measured.npz")["edges"]
    with Pool(5) as pool:
        points, walls = zip(*pool.map(scan, range(len(pitch))), strict=True)
    points = np.array(points)
    depths = points[:, :, 0] * np.cos(pitch[:, None]) - points[:, :, 2] * np.sin(
        pitch[:, None]
    )
    with Pool(5) as pool:
        stats = np.array(pool.map(compare, range(len(edges))))
    np.savez(p / "verify.npz", stats=stats, walls=walls)
    print(site, len(stats), np.percentile(np.abs(walls), [5, 50, 95]), flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        run(s)
