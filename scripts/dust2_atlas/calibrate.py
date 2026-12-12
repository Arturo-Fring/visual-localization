"""Локальная калибровка логарифма глубины по разреженным трекам двух типов."""

import sys

import cv2
import numpy as np
from common import D
from layers import field
from space import axes, grid


def samples(data):
    v = data["view"]
    depth = np.sum((data["xyz"] - data["T"][v, :, 3]) * data["T"][v, :, 2], axis=1)
    groups = {}
    good = (data["length"] >= 3) & (data["error"] < 1.2) & (depth > 0)
    order = v.argsort()
    limits = np.searchsorted(v[order], np.arange(len(data["ids"]) + 1))
    for j in np.flatnonzero(data["valid"]):
        ii = order[limits[j] : limits[j + 1]]
        ii = ii[good[ii]]
        groups[data["ids"][j]] = np.c_[data["uv"][ii], depth[ii]]
    return groups


def correction(z, obs, step):
    # Робастная зависимость log(Z_SfM / Z_net) от log(Z_net).
    if len(obs) < 8:
        return z
    x, y = np.rint((obs[:, :2] + 0.5) * z.shape[1] / 480 - 0.5).astype(int).T
    pred = z[y.clip(0, z.shape[0] - 1), x.clip(0, z.shape[1] - 1)]
    ok = (pred > 0) & (obs[:, 2] > 0.3 * step) & (obs[:, 2] < 65 * step)
    if ok.sum() < 8:
        return z
    pred, gt = pred[ok], obs[ok, 2]
    base = np.log(pred / step)
    ratios = np.log(gt / pred)
    knots = np.linspace(-1, 4, 19)
    val = []
    for p in knots:
        dist = np.abs(base - p)
        ix = np.argpartition(dist, min(len(dist) - 1, 15))[:16]
        ix = np.flatnonzero(dist < 0.36) if (dist < 0.36).sum() >= 16 else ix
        val.append(np.median(ratios[ix]))
    val = np.clip(val, -0.9, 0.9)
    val = np.convolve(np.pad(val, 1, mode="edge"), [0.2, 0.6, 0.2], "valid")
    # Упорядочиваем глубины в узлах таблицы поправок.
    depths = step * np.exp(knots)
    table = depths * np.exp(val)
    table = np.maximum.accumulate(table)
    return (z * np.interp(z, depths, table / depths)).astype("f")


def run(method):
    a = dict(np.load(D / "clean/sparse.npz"))
    origin, B, pitch = axes(a["T"][a["valid"]])
    groups = samples(a)
    aux = samples(dict(np.load(D / "clearnet/sparse.npz")))
    data = np.load(D / ("bridge_" + method) / "sparse.npz")
    out = D / ("z_refine_" + method)
    out.mkdir(exist_ok=True)
    for i in data["ids"][data["valid"]]:
        f = out / f"depth{i:05}.npz"
        if f.exists():
            continue
        z, c = field(method, i)
        if i in groups:
            z = correction(z, np.vstack([groups[i], aux[i]]), pitch * 5)
        np.savez(f, z=z.astype("f2"), conf=c.astype("f2"))
    link = D / ("bridge_refine_" + method)
    if not link.exists():
        link.symlink_to("bridge_" + method)
    ids = data["ids"][data["valid"]]
    poses = data["T"][data["valid"]]
    for q in [0, 0.5]:

        def stream(q=q):
            for i in ids:
                z, c = field("refine_" + method, i)
                yield z, (c >= np.quantile(c, q)) & (z > 0)

        xy, votes = grid(poses, stream(), origin, B, pitch)
        np.savez(
            D / f"cells_refine_{method}_{q}.npz",
            xy=xy,
            votes=votes,
            origin=origin,
            B=B,
            pitch=pitch,
        )
    print(method, len(ids), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for method in sys.argv[1:]:
        run(method)
