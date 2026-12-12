"""Новые маршруты и управляемая досъёмка. Только генератор видит позы."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import raster
import sample
from cache_guard import Artifact, numbered, signature
from raster import RAW, Raster, optical
from sample import stress

BASE = Path(".lab/dust2")
OUT = BASE / "topology"
SITES = ["mid", "court", "vault"]


def plan(site):
    from scipy.sparse.csgraph import shortest_path

    rng = np.random.default_rng(8152 + SITES.index(site))
    a = np.load(BASE / "atlas" / site / "eval/plan.npz")
    vertices = a["vertices"]
    indices = {tuple(v): i for i, v in enumerate(vertices)}
    graph = json.loads((BASE / "global-audit-connected.json").read_text())
    used = set(map(tuple, a["used"]))
    adj = np.zeros((len(vertices), len(vertices)))
    for edge in graph["edges"]:
        u, v = [indices.get(tuple(graph["vertices"][k])) for k in edge["ends"]]
        if u is None or v is None:
            continue
        adj[u, v] = adj[v, u] = np.linalg.norm(vertices[u] - vertices[v]) * (
            1.9 if tuple(sorted((u, v))) in used else 1
        )
    runs = []
    for j in range(8):
        start = int(rng.integers(len(adj)))
        route = [start]
        length = 0.0
        while length < 35:
            d, prev = shortest_path(adj, indices=start, return_predecessors=True)
            end = int(rng.choice(np.flatnonzero(d >= np.quantile(d, 0.75))))
            path = [end]
            while path[-1] != start:
                path.append(int(prev[path[-1]]))
            for u, v in zip(path[1:], path[:-1], strict=True):
                adj[u, v] *= 1.6
                adj[v, u] = adj[u, v]
                length += np.linalg.norm(vertices[v] - vertices[u])
            route.extend(path[-2::-1])
            start = end
        p = vertices[route]
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        t = np.arange(150)
        step = 0.15 + 0.063 * np.sin(0.16 * t + j) + 0.038 * np.cos(0.37 * t)
        step[60:67] = 0
        s = 0.071 + np.cumsum(step)

        def interp(x, arc=arc, p=p):
            return np.array([np.interp(x, arc, col) for col in p.T]).T

        pos = interp(s)
        vec = interp(s + 1.05) - interp(s - 1.05)
        theta = np.unwrap(np.arctan2(vec[:, 1], vec[:, 0]))
        w = np.hanning(17)
        theta = np.convolve(np.pad(theta, 8, mode="edge"), w / w.sum(), "valid")
        yaw = (
            theta
            + [0, np.pi / 2, np.pi, -np.pi / 2][j % 4]
            + 0.57 * np.sin(0.11 * t + j)
            + 0.42 * np.sin(0.037 * t + j)
        )
        pos[:, 2] += 0.49 + 0.026 * (j % 4) + 0.015 * np.cos(t * 0.081)
        runs.append(np.c_[pos, yaw, np.deg2rad(2 + 9 * np.sin(t * 0.105 + j))])
    dest = OUT / site / "eval"
    dest.mkdir(parents=True, exist_ok=True)
    file = dest / "passes.npy"
    if file.exists():
        np.testing.assert_array_equal(np.load(file), runs)
    else:
        np.save(file, runs)
    print(site, len(adj), len(runs))


def render(site, cam, mode, scene_key):
    dest = OUT / site
    if mode in ("passes", "offset", "reserve"):
        poses = np.load(dest / "eval" / f"{mode}.npy").reshape(-1, 5)
    else:
        entries = np.load(dest / (mode + ".npz"))
        poses = np.load(BASE / "atlas" / site / "eval/plan.npz")["poses"][
            entries["ids"]
        ].copy()
        poses[:, 3] += entries["turn"]
    folder = dest / mode
    folder.mkdir(exist_ok=True)
    # При изменении плана прежний номер кадра может означать другой ракурс.
    # Хеши плана остаются в генераторе и не участвуют в поиске места.
    key = signature(
        [__file__, raster.__file__, sample.__file__],
        site,
        mode,
        cv2.__version__,
        scene_key,
    )
    expected = {f"{i:05}.png" for i in range(len(poses))}
    if any(f.name not in expected for f in folder.glob("*.png")):
        raise ValueError(
            f"В {folder} есть посторонние кадры. Нужен отдельный каталог для этой серии"
        )
    for i, p in enumerate(poses):
        f = folder / f"{i:05}.png"
        cache = Artifact(f, signature([], key, i, p.tolist()))
        if cache.current():
            continue
        im = cam.capture(p[:3], optical(*p[3:]), False)[0][:, :, ::-1]
        if mode in ("passes", "offset", "reserve") and i // 150 in [1, 3, 4, 6]:
            im = stress(
                im,
                (60000 if mode == "reserve" else 37000) + SITES.index(site) * 2000 + i,
            )
        if not cv2.imwrite(str(f), im):
            raise OSError(f)
        cache.commit()
    numbered(folder, len(poses))
    print(site, mode, len(poses), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    mode = sys.argv[1]
    if mode not in {"plan", "passes", "offset", "reserve", "shots", "sight"}:
        raise SystemExit("Неизвестный режим")
    sites = sys.argv[2:] or SITES
    if not set(sites) <= set(SITES):
        raise SystemExit("Неизвестная зона")
    if mode != "plan":
        camera = Raster()
        scene_key = signature(sorted(f for f in RAW.rglob("*") if f.is_file()))
    for site in sites:
        if mode == "plan":
            plan(site)
        else:
            render(site, camera, mode, scene_key)
