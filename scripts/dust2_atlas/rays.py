"""Подтверждение концов лучей соседними видами, без эталонной сетки."""

import sys

import numpy as np
from common import D, K
from layers import field
from space import axes, grid


def run(tag):
    a = np.load(D / "clean/sparse.npz")
    origin, B, pitch = axes(a["T"][a["valid"]])
    data = np.load(D / ("bridge_" + tag) / "sparse.npz")
    ids = data["ids"][data["valid"]]
    T = data["T"][data["valid"]]
    only = []
    # Память ограничена полями Z в float16.
    zs = np.array([field(tag, i)[0].astype("f2") for i in ids])
    h, w = zs.shape[1:]
    u = np.arange(1, 479, 3)
    for i, t in enumerate(T):
        a = B[:, 2] @ t[:, :3]
        v = K[1, 2] - (a[0] * (u - K[0, 2]) + a[2] * K[0, 0]) / a[1]
        x = np.rint((u + 0.5) * w / 480 - 0.5).astype(int)
        y = np.rint((v + 0.5) * h / 360 - 0.5).astype(int).clip(0, h - 1)
        z = zs[i, y, x].astype(float)
        xyz = (np.c_[u, v, np.ones(len(u))] @ np.linalg.inv(K).T * z[:, None]) @ t[
            :, :3
        ].T + t[:, 3]
        baseline = np.linalg.norm(T[:, :, 3] - t[:, 3], axis=1) / pitch
        cos = T[:, :, 2] @ t[:, 2]
        good = (baseline > 2) & (baseline < 23) & (cos > 0.35)
        idx = np.flatnonzero(good)
        idx = idx[np.argsort(baseline[idx] + 10 * (1 - cos[idx]))[:12]]
        rel = (xyz[None] - T[idx, None, :, 3]) @ T[idx, :, :3]
        proj = rel @ K.T
        uv = proj[:, :, :2] / np.maximum(0.0001, proj[:, :, 2:])
        p, q = np.rint((uv + 0.5) * w / 480 - 0.5).astype(int).transpose(2, 0, 1)
        valid = (p >= 0) & (q >= 0) & (p < w) & (q < h) & (rel[:, :, 2] > pitch)
        depth = zs[idx[:, None], q.clip(0, h - 1), p.clip(0, w - 1)].astype(float)
        match = (
            abs(depth - rel[:, :, 2]) < (0.035 * rel[:, :, 2] + pitch * 0.45)
        ) & valid
        count = match.sum(0)
        raw = np.zeros((h, w), "f")
        raw[y, x] = count
        only.append(raw)
    for threshold in [1, 3]:
        xy, votes = grid(
            T, zip(zs, only, strict=True), origin, B, pitch, limit=threshold - 0.5
        )
        np.savez(
            D / f"cells_{tag}_mv{threshold}.npz",
            xy=xy,
            votes=votes,
            origin=origin,
            B=B,
            pitch=pitch,
        )
        print(tag, threshold, len(xy), flush=True)


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        run(tag)
