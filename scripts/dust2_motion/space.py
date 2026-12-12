"""Слои в системе RGB-реконструкции. Шаг сетки задаётся масштабом движения."""

import json
import sys

import numpy as np
from common import D, K, rgb
from scipy.spatial import cKDTree


def axes(T):
    c = T[:, :, 3]
    _, _, v = np.linalg.svd(c - c.mean(0), full_matrices=False)
    up = v[2] * np.sign(-np.median(T[:, :, 1] @ v[2]))
    basis = np.stack([v[0], np.cross(up, v[0]), up], axis=1)
    pitch = np.median(np.linalg.norm(np.diff(c, axis=0), axis=1)) / 5
    return c.mean(0), basis, pitch


def cast(T, z, conf, up, basis, origin, pitch, limit=0.45):
    # Горизонтальные лучи в плоскости камеры. Не доказывают просвет под корпус.
    u = np.arange(1, 479, 3)
    r = T[:, :3]
    a = up @ r
    v = K[1, 2] - (a[0] * (u - K[0, 2]) + a[2] * K[0, 0]) / a[1]
    y, x = (
        np.rint((v + 0.5) * z.shape[0] / 360 - 0.5).astype(int),
        np.rint((u + 0.5) * z.shape[1] / 480 - 0.5).astype(int),
    )
    ok = (y >= 0) & (y < z.shape[0])
    y = y.clip(0, z.shape[0] - 1)
    ok &= (conf[y, x] > limit) & (z[y, x] > 0)
    rays = np.c_[u, v, np.ones(len(u))] @ np.linalg.inv(K).T
    delta = (rays[ok] * z[y[ok], x[ok], None]) @ r.T @ basis[:, :2] / pitch
    length = np.linalg.norm(delta, axis=1)
    start = (T[:, 3] - origin) @ basis[:, :2] / pitch
    idx = np.arange(0, 75, 0.72)
    free = idx[None, :] < length[:, None] - 1.5
    samples = (
        start
        + (delta / np.maximum(length[:, None], 1e-8))[:, None, :] * idx[None, :, None]
    )
    return np.unique(np.rint(samples[free]).astype(int), axis=0), np.unique(
        np.rint(start + delta[length <= 75]).astype(int), axis=0
    )


def grid(T, stream, origin, basis, pitch, limit=0.45):
    cells = {}
    for t, (z, c) in zip(T, stream, strict=True):
        free, hit = cast(t, z, c, basis[:, 2], basis, origin, pitch, limit)
        for i, arr in enumerate([free, hit]):
            for pt in arr:
                cell = cells.setdefault(tuple(pt), [0, 0])
                cell[i] += 1
    return np.array(list(cells)), np.array(list(cells.values()))


def depths(ids, variant):
    for i in ids:
        with np.load(D / variant / f"depth{i:05}.npz") as data:
            yield data["z"].astype("f"), data["conf"].astype("f")


def surfaces(ids, T, step=12):
    pts = []
    colors = []
    scores = []
    for i, t, (z, c) in zip(ids, T, depths(ids, "pix_layer")):
        y, x = np.mgrid[4:252:step, 4:336:step]
        good = (c[y, x] > 0.45) & (z[y, x] < 8)
        y, x = y[good], x[good]
        uv = (np.c_[x, y] + 0.5) / 0.7 - 0.5
        pts.append(
            (np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K).T * z[y, x, None])
            @ t[:, :3].T
            + t[:, 3]
        )
        xx, yy = uv.round().astype(int).T
        colors.append(rgb(i)[yy, xx])
        scores.append(c[y, x])
    np.savez(
        D / "surface.npz",
        xyz=np.vstack(pts).astype("f"),
        rgb=np.vstack(colors),
        conf=np.concatenate(scores),
    )


def topology(data, valid, xy, step, B):
    # Выбор центров по наблюдённой траектории, без карты проходимости.
    seeds = [0]
    while True:
        dist = cKDTree(xy[seeds]).query(xy)[0]
        if max(dist) < step * 14:
            break
        seeds.append(int(dist.argmax()))
    node = cKDTree(xy[seeds]).query(xy)[1]
    ids = data["ids"][valid]
    physical = {}
    for i in range(len(ids) - 1):
        a, b = map(int, node[i : i + 2])
        if a == b or ids[i + 1] - ids[i] != 8:
            continue
        physical.setdefault(tuple(sorted([a, b])), []).append(
            [int(ids[i]), int(ids[i + 1])]
        )
    groups = [set() for _ in seeds]
    hist = np.zeros((len(seeds), 8), int)
    for i, j in enumerate(np.flatnonzero(valid)):
        groups[node[i]].update(data["track"][data["view"] == j].tolist())
        forward = data["T"][j, :, 2] @ B[:, :2]
        hist[node[i], int(np.arctan2(forward[1], forward[0]) * 4 / np.pi // 1) % 8] += 1
    visual = []
    for i, a in enumerate(groups):
        for j, b in enumerate(groups[:i]):
            if len(a & b) >= 25:
                visual.append([j, i, len(a & b)])
    # Предложения только в ранее наблюдавшихся точках, сектор без наблюдений.
    suggest = []
    for i in range(len(seeds)):
        for j in np.flatnonzero(hist[i] == 0):
            suggest.append([i, int(ids[seeds[i]]), int(45 * j + 22)])
    result = {
        "basis": B.tolist(),
        "seed_ids": ids[seeds].tolist(),
        "ids": ids.tolist(),
        "node": node.tolist(),
        "physical": [[a, b, v] for (a, b), v in physical.items()],
        "visual": visual,
        "yaw_counts": hist.tolist(),
        "candidates": suggest,
    }
    (D / "topology.json").write_text(json.dumps(result, indent=1))
    print(len(seeds), len(physical), len(visual), len(suggest))


if __name__ == "__main__":
    data = dict(np.load(D / "loops/sparse.npz"))
    valid = data["valid"]
    T = data["T"][valid]
    ids = data["ids"][valid]
    origin, B, pitch = axes(T)
    topology(data, valid, (T[:, :, 3] - origin) @ B[:, :2], pitch, B)
    if "--topology-only" in sys.argv:
        sys.exit(0)
    surfaces(ids, T)
    for tag, limit in [("pi_layer", 0.45), ("pix_layer", 0.45), ("pix_layer", 0.7)]:
        xy, votes = grid(T, depths(ids, tag), origin, B, pitch, limit)
        np.savez(
            D / f"grid_{tag}_{limit}.npz",
            xy=xy,
            votes=votes,
            origin=origin,
            B=B,
            pitch=pitch,
        )
        print(tag, limit, len(xy))
