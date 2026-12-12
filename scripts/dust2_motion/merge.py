"""Привязка прогнозов Z к опорам SfM. Масштаб из кадрового соответствия, без GT."""

import sys

import cv2
import numpy as np
from common import D, K, key


def registered(data):
    ids, T, ok = data["ids"], data["T"], data["valid"]
    view, xyz, uv = data["view"], data["xyz"], data["uv"]
    z = np.sum((xyz - T[view, :, 3]) * T[view, :, 2], axis=1)
    return {i: (j, uv[view == j], z[view == j]) for j, i in enumerate(ids) if ok[j]}


def layer(tag):
    data = dict(np.load(D / "loops/sparse.npz"))
    records = registered(data)
    T = data["T"]
    out = D / tag
    out.mkdir(exist_ok=True)
    if tag == "wheel":
        lengths = np.load(D / "wheel.npy")
        ids = data["ids"]
        use = data["valid"][:-1] & data["valid"][1:] & (np.diff(ids) == 8)
        arc = np.diff(np.r_[0, np.cumsum(lengths)][ids])
        scale = np.median(
            arc[use] / np.linalg.norm(np.diff(T[:, :, 3], axis=0)[use], axis=1)
        )
        T[:, :, 3] *= scale
        data["xyz"] *= scale
        np.savez(out / "sparse.npz", **data)
        print(tag, scale)
        return
    neural = tag != "depth"
    if neural:
        # Использовать центральную часть перекрывающихся окон.
        index = {}
        for path in sorted((D / tag.split("_")[0]).glob("*.npz")):
            with np.load(path) as a:
                for n, i in enumerate(a["ids"]):
                    if i not in index or abs(n - 4) < abs(index[i][1] - 4):
                        index[i] = (path, n)

    def frame(i):
        if not neural:
            z = np.load(D / "z" / f"{i:05}.npy").astype("f")
            return z, (z < 15).astype("f")
        path, n = index[i]
        with np.load(path) as a:
            return a["z"][n].astype("f"), a["conf"][n].astype("f")

    def coords(uv, z):
        x, y = np.rint((uv + 0.5) * z.shape[1] / 480 - 0.5).astype(int).T
        return y.clip(0, z.shape[0] - 1), x.clip(0, z.shape[1] - 1)

    scales = {}
    for i, (j, uv, depth) in records.items():
        z, c = frame(i)
        idx = coords(uv, z)
        use = (c[idx] > 0.3) & (depth > 0) & (z[idx] > 0.01)
        if use.sum() >= 10:
            scales[i] = np.median(z[idx][use] / depth[use])
    global_scale = np.median(list(scales.values()))
    print(tag, len(scales), np.percentile(list(scales.values()), [5, 50, 95]))
    if not neural:
        T[:, :, 3] *= global_scale
    points = []
    for i, (j, _, _) in records.items():
        if i not in scales:
            continue
        z, c = frame(i)
        if neural:
            z /= scales[i]
        p, d = key(i)
        idx = coords(p, z)
        good = (
            (c > 0.45) & (cv2.dilate(z, None) - cv2.erode(z, None) < 0.12 * z) & (z > 0)
        )
        q = np.flatnonzero(good[idx])[:450]
        xyz = (np.c_[p[q], np.ones(len(q))] @ np.linalg.inv(K).T * z[idx][q, None]) @ T[
            j, :, :3
        ].T + T[j, :, 3]
        points.append((xyz, d[q], p[q], np.full(len(q), j)))
        if neural:
            np.savez(out / f"depth{i:05}.npz", z=z.astype("f2"), conf=c.astype("f2"))
    xyz, d, uv, v = map(np.concatenate, zip(*points))
    np.savez(
        out / "sparse.npz",
        xyz=xyz,
        d=d,
        uv=uv,
        view=v,
        track=np.arange(len(v)),
        error=np.zeros(len(v)),
        T=T,
        ids=data["ids"],
        valid=data["valid"],
    )
    np.savez(out / "scale.npz", ids=list(scales), scales=list(scales.values()))


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        layer(tag)
