"""Глубина и опоры нейросетей, согласованные с опорными камерами SfM."""

import sys

import cv2
import numpy as np
from common import D, K, key
from consensus import order
from space import axes, grid


def estimate(method):
    a = dict(np.load(D / "clean/sparse.npz"))
    cam = dict(np.load(D / ("bridge_" + method) / "sparse.npz"))
    cam["T"]
    v = a["view"]
    depth = np.sum((a["xyz"] - a["T"][v, :, 3]) * a["T"][v, :, 2], axis=1)
    groups = {}
    for j in np.flatnonzero(a["valid"]):
        idx = np.flatnonzero(v == j)
        groups[a["ids"][j]] = a["uv"][idx], depth[idx]
    step = np.median(np.linalg.norm(np.diff(a["T"][a["valid"], :, 3], axis=0), axis=1))
    out = D / ("z_" + method)
    out.mkdir(exist_ok=True)
    windows = order(method)
    chosen = {}
    for f in windows:
        for j in range(9):
            i = (int(f.stem) + j) * 8
            if i not in chosen or abs(j - 4) < chosen[i][0]:
                chosen[i] = abs(j - 4), f
    for f in windows:
        with np.load(f) as w:
            ids = w["ids"]
            z = w["z"].astype("f")
            conf = w["conf"].astype("f")
            poses = w["T"]
        h, b = z.shape[1:]
        scales = []
        for j, i in enumerate(ids):
            if i not in groups:
                continue
            uv, z0 = groups[i]
            x, y = np.rint((uv + 0.5) * b / 480 - 0.5).astype(int).T
            idx = y.clip(0, h - 1), x.clip(0, b - 1)
            use = (z0 > 0) & (z[j][idx] > 0)
            if use.sum() > 10:
                scales.append(np.median(z[j][idx][use] / z0[use]))
        fallback = (
            np.median(np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)) / step
        )
        prior = np.median(scales) if scales else fallback
        for j, i in enumerate(ids):
            if chosen[i][1] != f or not cam["valid"][i // 8]:
                continue
            scale = prior
            if i in groups:
                uv, z0 = groups[i]
                x, y = np.rint((uv + 0.5) * b / 480 - 0.5).astype(int).T
                idx = y.clip(0, h - 1), x.clip(0, b - 1)
                use = (z0 > 0) & (z[j][idx] > 0)
                if use.sum() > 10:
                    scale = np.median(z[j][idx][use] / z0[use])
            if not np.isfinite(scale) or scale < 1e-8:
                continue
            np.savez(
                out / f"depth{i:05}.npz",
                z=np.clip(z[j] / scale, 0, 65000).astype("f2"),
                conf=conf[j].astype("f2"),
                scale=scale,
            )
    return cam


def field(method, i):
    with np.load(D / ("z_" + method) / f"depth{i:05}.npz") as w:
        return w["z"].astype("f"), w["conf"].astype("f")


def layers(method):
    refined = method.startswith("refine_")
    cam = (
        np.load(D / ("bridge_" + method) / "sparse.npz")
        if refined
        else estimate(method)
    )
    a = dict(np.load(D / "clean/sparse.npz"))
    use = cam["valid"]
    ids = cam["ids"][use]
    poses = cam["T"][use]
    origin, B, pitch = axes(a["T"][a["valid"]])

    def stream():
        for i in ids:
            z, c = field(method, i)
            yield z, c

    for quantile in [] if refined else [0, 0.5]:

        def selected(q=quantile):
            for z, c in stream():
                yield z, (c >= np.quantile(c, q)) & (z > 0)

        xy, votes = grid(poses, selected(), origin, B, pitch)
        np.savez(
            D / f"cells_{method}_{quantile}.npz",
            xy=xy,
            votes=votes,
            origin=origin,
            B=B,
            pitch=pitch,
        )
    # Отдельная карта с нейросетевой Z, равное правило отбора для всех сетей.
    bank = []
    for i, t, (z, c) in zip(ids, poses, stream(), strict=True):
        uv, desc = key(i)
        x, y = np.rint((uv + 0.5) * z.shape[1] / 480 - 0.5).astype(int).T
        ix = y.clip(0, z.shape[0] - 1), x.clip(0, z.shape[1] - 1)
        good = (
            (z > 0)
            & (z < 100 * pitch)
            & (c >= np.quantile(c, 0.25))
            & (cv2.dilate(z, None) - cv2.erode(z, None) < 0.12 * z)
        )
        q = np.flatnonzero(good[ix])[:300]
        p = (np.c_[uv[q], np.ones(len(q))] @ np.linalg.inv(K).T * z[ix][q, None]) @ t[
            :, :3
        ].T + t[:, 3]
        bank.append((p, desc[q], uv[q], np.full(len(q), i // 8)))
    xyz, d, uv, v = map(np.concatenate, zip(*bank))
    np.savez(
        D / ("z_" + method) / "sparse.npz",
        xyz=xyz,
        d=d,
        uv=uv,
        view=v,
        track=np.arange(len(v)),
        error=np.zeros(len(v)),
        T=cam["T"],
        ids=cam["ids"],
        valid=use,
    )
    print(method, len(ids), len(v), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for method in sys.argv[1:]:
        layers(method)
