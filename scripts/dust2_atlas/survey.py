"""Симулятор Atlas. Планирование и истинная геометрия изолированы от картографии."""

import hashlib
import heapq
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from raster import Raster, calibration, optical
from sample import stress

ROOT = Path(".lab/dust2/atlas")
SITES = {
    "mid": ("N05", 36, 1401),
    "court": ("G18", 30, 2401),
    "vault": ("G17", 14, 3401),
}


def shortest(adj, u, costs):
    d = np.full(len(adj), np.inf)
    d[u] = 0
    q = [(0, u)]
    parent = {}
    while q:
        w, i = heapq.heappop(q)
        if w > d[i]:
            continue
        for j, l in adj[i].items():
            val = w + l * (1 + costs.get(tuple(sorted((i, j))), 0))
            if val < d[j]:
                d[j] = val
                parent[j] = i
                heapq.heappush(q, (val, j))
    return d, parent


def plan(site):
    name, count, seed = SITES[site]
    rng = np.random.default_rng(seed)
    source = ROOT.parent / "global-audit-connected.json"
    graph = json.loads(source.read_text())
    survey = json.loads(
        (ROOT.parent / "global-survey/simulation/survey.json").read_text()
    )
    root = survey["nodes"][name]["vertex"]
    adj = {}
    for e in graph["edges"]:
        a, b = e["ends"]
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    keys = [root]
    index = {root: 0}
    for k in keys:
        for j in sorted(adj[k]):
            if j not in index:
                index[j] = len(keys)
                keys.append(j)
    xyz = np.array([graph["vertices"][k] for k in keys])
    g = [
        {index[j]: np.linalg.norm(xyz[i] - xyz[index[j]]) for j in adj[k]}
        for i, k in enumerate(keys)
    ]
    centers = [0]
    dist = [shortest(g, 0, {})[0]]
    while np.min(dist, axis=0).max() > 2.7:
        centers.append(int(np.argmax(np.min(dist, axis=0))))
        dist.append(shortest(g, centers[-1], {})[0])
    path = [0]
    cuts = [0]
    cost = {}
    for phase in range(2):
        # Одинаковые крайние точки, разная последовательность. Повторные участки дороже.
        left = list(range(1, min(count, len(centers))))
        while left or path[-1] != 0:
            s = path[-1]
            d, parent = shortest(g, s, cost)
            if left:
                order = sorted(left, key=lambda i: d[centers[i]])
                idx = order[rng.integers(min(1 + phase, len(order)))]
                left.remove(idx)
                end = centers[idx]
            else:
                end = 0
            rev = []
            while end != s:
                rev.append(end)
                e = tuple(sorted((end, parent[end])))
                cost[e] = cost.get(e, 0) + 0.5
                end = parent[end]
            path.extend(reversed(rev))
        cuts.append(len(path) - 1)
    p = xyz[path]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    a = np.arange(0, s[-1], 0.09)

    def interp(t):
        return np.array([np.interp(t, s, c) for c in p.T]).T

    pos = interp(a)
    diff = interp(a + 1.35) - interp(a - 1.35)
    w = np.hanning(55)
    yaw = np.convolve(
        np.pad(np.unwrap(np.arctan2(diff[:, 1], diff[:, 0])), 27, mode="edge"),
        w / w.sum(),
        "valid",
    )
    side = np.clip((a - s[cuts[1]]) / 5, 0, 1)
    yaw += 0.54 * np.sin(0.44 * a) + side * (1.55 + 0.33 * np.cos(0.92 * a))
    pitch = np.deg2rad(3 + 5 * np.sin(0.38 * a) + side * 4 * np.sin(0.91 * a))
    pos[:, 2] += 0.54 + 0.055 * side
    poses = np.c_[pos, yaw, pitch]
    q = []
    edges = []
    for i, adjacent in enumerate(g):
        for j in adjacent:
            if j <= i or (i, j) in cost:
                continue
            u = xyz[i] + rng.uniform(0.1, 0.9) * (xyz[j] - xyz[i])
            if np.linalg.norm(pos[:, :2] - u[:2], axis=1).min() < 0.38:
                continue
            u[2] += rng.uniform(0.45, 0.66)
            q.append([*u, rng.uniform(-np.pi, np.pi), np.deg2rad(rng.uniform(-10, 16))])
            edges.append([i, j])
    perm = rng.permutation(len(q))
    queries = np.array(q)[perm]
    assert queries.shape == (len(q), 5)
    root = ROOT / site
    for sub in ["rgb", "eval", "eval/z", "queries", "stress"]:
        (root / sub).mkdir(parents=True, exist_ok=True)
    data = {
        "poses": poses,
        "queries": queries,
        "path": path,
        "used": sorted(cost),
        "edges": np.array(edges)[perm],
        "vertices": xyz,
        "labels": np.argmin(dist, 0),
        "cut": np.searchsorted(a, s[cuts[1]]),
        "source": hashlib.sha256(source.read_bytes()).hexdigest(),
    }
    f = root / "eval/plan.npz"
    if f.exists():
        with np.load(f) as old:
            for k, v in data.items():
                np.testing.assert_array_equal(old[k], v)
    else:
        np.savez(f, **data)
    np.save(root / "K.npy", calibration())
    print(
        site,
        len(g),
        len(centers),
        round(s[-1], 2),
        len(poses),
        len(q),
        len(cost),
        data["cut"],
        flush=True,
    )


def capture(cam, site):
    root = ROOT / site
    data = np.load(root / "eval/plan.npz")
    for folder, frames in [("rgb", data["poses"]), ("queries", data["queries"])]:
        for i, p in enumerate(frames):
            f = root / folder / f"{i:05}.png"
            zpath = root / "eval/z" / f"{i:05}.npy"
            alt = root / "stress" / f.name
            ref = folder == "rgb"
            if f.exists() and (zpath if ref else alt).exists():
                continue
            rgb, z = cam.capture(p[:3], optical(*p[3:]), ref)
            if ref:
                np.save(zpath, z.astype("f2"))
            elif not cv2.imwrite(
                str(alt), stress(rgb[:, :, ::-1], SITES[site][2] * 100 + i)
            ):
                raise OSError(alt)
            if not cv2.imwrite(str(f), rgb[:, :, ::-1]):
                raise OSError(f)
            if i % 500 == 0:
                print(site, folder, i, flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(2)
    sites = sys.argv[2:] or list(SITES)
    if sys.argv[1] == "plan":
        for site in sites:
            plan(site)
    elif sys.argv[1] == "capture":
        camera = Raster()
        for site in sites:
            capture(camera, site)
