"""Полноразмерное фотометрическое и окклюзионное свидетельство для двух панорам."""

from multiprocessing import get_context

import cv2
import numpy as np
from visual import ROOT, rig, rotation


def load():
    global points, colors, project, e, fields
    e = np.load(ROOT / "links.npz")["edges"]
    data = np.load(ROOT / "tiles.npz")
    points = data["p"][:, ::5].astype("f")
    colors = data["l"].reshape(len(points), -1)[:, ::5].astype("f")
    project = np.array([np.load(ROOT / "K.npy") @ rig(i) for i in range(6)], "f")
    cache = ROOT / "panorama.npy"
    if not cache.exists():
        a = np.lib.format.open_memmap(
            cache.with_suffix(".partial.npy"),
            mode="w+",
            dtype="u2",
            shape=(len(points), 6, 360, 480, 2),
        )
        for i, path in enumerate(sorted((ROOT / "world").glob("?????.png"))):
            a[i // 6, i % 6, :, :, 0] = np.minimum(
                65535, np.load(path.with_suffix(".npy")) * 1000
            )
            a[i // 6, i % 6, :, :, 1] = cv2.imread(str(path), 0)
            if i % 600 == 599:
                a.flush()
        del a
        cache.with_suffix(".partial.npy").replace(cache)
    fields = np.load(cache, mmap_mode="r")


def compare(i, j, r, t):
    # Перенос в j каждого измерения станции i и выбор оптической оси с минимальным углом.
    q = points[i] @ r.T + t
    view = np.rint(np.arctan2(q[:, 1], q[:, 0]) * (3 / np.pi)).astype(int) % 6
    cam = np.einsum("ijk,ik->ij", project[view], q)
    z = cam[:, 2]
    x, y = np.rint(cam[:, :2] / z[:, None].clip(0.01)).astype(int).T
    ok = (
        (z > 0.2)
        & (z < 16)
        & (x >= 0)
        & (x < 480)
        & (y >= 0)
        & (y < 360)
        & (np.linalg.norm(points[i], axis=1) < 16)
    )
    d, l = fields[j, view[ok], y[ok], x[ok]].astype("f").T
    delta = d * 0.001 - z[ok]
    tol = 0.03 + 0.015 * z[ok]
    overlap = np.abs(delta) < tol
    photo = np.abs(l - colors[i, ok]) <= 12
    return np.array(
        [
            ok.sum(),
            overlap.sum(),
            (delta > tol).sum(),
            (overlap & photo).sum(),
            (overlap & ~photo).sum(),
        ]
    )


def edge(row):
    i, j, yaw, x, y, z, *_ = row
    i, j = int(i), int(j)
    r = rotation(yaw)
    t = np.array([x, y, z])
    return compare(j, i, r, t) + compare(i, j, r.T, -t @ r)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    load()
    print("loaded", flush=True)
    with get_context("fork").Pool(4) as pool:
        out = np.array(list(pool.imap(edge, e, chunksize=32)))
    np.save(ROOT / "overlap.npy", out)
