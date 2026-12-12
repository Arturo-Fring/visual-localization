"""Организация съёмки. Только этот модуль и оценщик имеют доступ к разметке."""

import heapq
import json
from pathlib import Path

import cv2
import numpy as np
from raster import Raster, calibration, optical
from sample import stress

D = Path(".lab/dust2/motion")
A = D.parent / "anchor"
m = json.loads((A / "map.json").read_text())
x = np.array(m["xyz"])
adj = [{} for _ in x]
for u, v in m["edges"]:
    adj[u][v] = adj[v][u] = np.linalg.norm(x[u] - x[v])


def track():
    # Маршрут задаёт только симулятор. Повторные участки штрафуются.
    way = [
        35,
        25,
        0,
        29,
        12,
        27,
        7,
        16,
        0,
        44,
        6,
        23,
        10,
        4,
        32,
        55,
        9,
        36,
        13,
        44,
        35,
        7,
        25,
        12,
        0,
        44,
        22,
        9,
        38,
        10,
        49,
        6,
        36,
        55,
        32,
        4,
        17,
        13,
        44,
        29,
        35,
    ]
    path = [m["centers"][way[0]]]
    rng = np.random.default_rng(815)
    costs = {}
    for i, n in enumerate(way[1:]):
        start = path[-1]
        end = m["centers"][n]
        q = [(0, start)]
        parent = {start: None}
        dist = {start: 0}
        while q:
            w, u = heapq.heappop(q)
            if u == end:
                break
            if w > dist[u]:
                continue
            for v, d in adj[u].items():
                alt = w + d * (
                    1 + costs.get(tuple(sorted([u, v])), 0) + rng.uniform(0, 0.35)
                )
                if alt < dist.get(v, np.inf):
                    dist[v] = alt
                    parent[v] = u
                    heapq.heappush(q, (alt, v))
        rev = []
        while end != start:
            rev.append(end)
            costs[tuple(sorted([end, parent[end]]))] = 1.7
            end = parent[end]
        path.extend(reversed(rev))
        if i == 19:
            cut = len(path) - 1
    xyz = x[path]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]
    a = np.arange(0, s[-1], 0.09)

    def interp(t):
        return np.array([np.interp(t, s, c) for c in xyz.T]).T

    p = interp(a)
    direction = interp(a + 1.6) - interp(a - 1.6)
    yaw = np.unwrap(np.arctan2(direction[:, 1], direction[:, 0]))
    w = np.hanning(55)
    yaw = np.convolve(np.pad(yaw, 27, mode="edge"), w / w.sum(), "valid")
    yaw += 0.6 * np.sin(a * 0.52) + np.clip((a - s[cut]) / 5, 0, 1) * 1.6
    pitch = np.deg2rad(3 + 3 * np.sin(a * 0.6))
    p[:, 2] += 0.55
    return np.c_[p, yaw, pitch], set(costs), np.searchsorted(a, s[cut]), s[-1], path


def prepare():
    poses, used, cut, length, path = track()
    print(len(poses), cut, length, len(used))
    np.save(D / "eval/poses.npy", poses)
    np.save(D / "eval/path.npy", path)
    np.save(D / "K.npy", calibration())
    rng = np.random.default_rng(2387)
    delta = np.diff(poses[:, :3], axis=0)
    # Измерение длины пройденного пути с ошибкой масштаба, без мирового направления.
    np.save(
        D / "wheel.npy",
        np.linalg.norm(delta, axis=1) * 1.018 + rng.normal(0, 0.003, len(delta)),
    )
    queries = []
    for u, v in m["edges"]:
        if tuple(sorted((u, v))) in used:
            continue
        pos = x[u] + rng.uniform(0.1, 0.9) * (x[v] - x[u])
        if pos[0] > 5.7 or pos[1] > 2:
            continue
        if np.linalg.norm(poses[:, :2] - pos[:2], axis=1).min() < 0.45:
            continue
        queries.append(
            [
                pos[0],
                pos[1],
                pos[2] + rng.uniform(0.49, 0.61),
                rng.uniform(-np.pi, np.pi),
                np.deg2rad(rng.uniform(-7, 12)),
            ]
        )
    rng.shuffle(queries)
    if np.shape(queries) != (len(queries), 5) or not np.isfinite(queries).all():
        raise ValueError("Ожидаются конечные x, y, z, yaw, pitch")
    np.save(D / "eval/fresh.npy", queries)
    print("fresh", len(queries))
    for split in ["dev", "test"]:
        ids = [
            i
            for i, t in enumerate(json.loads((A / f"{split}_truth.json").read_text()))
            if t["center"][0] <= 5.7 and t["center"][1] <= 2
        ]
        print(split, len(ids))
        np.save(D / f"{split}_ids.npy", ids)
    return poses, queries


if __name__ == "__main__":
    cv2.setNumThreads(2)
    poses, queries = prepare()
    cam = Raster()
    for folder, frames in [("rgb", poses), ("queries", queries)]:
        for i, p in enumerate(frames):
            f = D / folder / f"{i:05}.png"
            ref = folder == "rgb"
            zpath = D / "z" / f"{i:05}.npy"
            if f.exists() and (not ref or zpath.exists()):
                continue
            rgb, z = cam.capture(np.array(p[:3]), optical(*p[3:]), ref)
            if ref:
                np.save(zpath, z.astype("f2"))
            assert cv2.imwrite(str(f), rgb[:, :, ::-1])
            if not ref:
                assert cv2.imwrite(
                    str(D / "queries" / f"s{i:05}.png"),
                    stress(rgb[:, :, ::-1], 17000 + i),
                )
            if i % 400 == 0:
                print(folder, i, flush=True)
