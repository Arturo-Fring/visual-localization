"""Только сторона симулятора. В банке не сохраняются мировые координаты и номера компонент."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(".lab/relay")
E = ROOT / "eval"


def plan():

    from scipy.interpolate import interp1d
    from scipy.ndimage import gaussian_filter1d
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components, dijkstra

    e = Path(".lab/dust2/global-audit-connected.json")
    data = json.loads(e.read_bytes())
    vertices = data["vertices"]
    pts = np.array(list(vertices.values()))
    m = {k: i for i, k in enumerate(vertices)}
    edges = {}
    for link in data["edges"]:
        a, b = [m[x] for x in link["ends"]]
        edges[a, b] = np.array(link["xyz"])
        edges[b, a] = edges[a, b][::-1]
    a, b = np.array(list(edges)).T
    net = csr_matrix((np.ones(len(a)), (a, b)), shape=(len(m),) * 2)
    _, comp = connected_components(net)
    order = np.argsort(-np.bincount(comp), kind="stable")
    rng = np.random.default_rng(141216)
    dist = np.full(len(pts), np.inf)
    stations = []
    while dist.max() > 2:
        i = int(np.argmax(dist))
        stations.append(i)
        dist = np.minimum(dist, dijkstra(net, indices=i))
    rng.shuffle(stations)
    az = rng.uniform(-np.pi, np.pi, len(stations))
    cams = pts[stations] + [0, 0, 0.55]
    angles = az[:, None] + np.arange(6) * np.pi / 3
    survey = np.c_[
        np.repeat(cams, 6, axis=0), angles.ravel(), np.full(angles.size, 0.035)
    ]
    E.mkdir(exist_ok=True, parents=True)
    np.savez(
        E / "world.npz",
        xyz=pts,
        comp=comp,
        edges=np.c_[a, b],
        stations=stations,
        az=az,
        poses=survey,
        sha=hashlib.sha256(e.read_bytes()).hexdigest(),
    )
    print(len(comp), len(order), len(stations), np.bincount(dist.astype(int)))
    seq = {s: [] for s in ("train", "dev", "test")}
    for rank, k in enumerate(order):
        split = ("train", "test", "dev", "train", "test")[rank % 5]
        ids = np.flatnonzero(comp == k)
        for rep in range(1 + len(ids) // 100):
            i = rng.choice(ids)
            parts = []
            length = 0
            while length < 20:
                d, pr = dijkstra(net, indices=i, return_predecessors=True)
                j = rng.choice(ids[d[ids] >= np.quantile(d[ids], 0.7)])
                if j == i:
                    continue
                rev = [j]
                while rev[-1] != i:
                    rev.append(pr[rev[-1]])
                for x, y in zip(rev[::-1], rev[-2::-1], strict=False):
                    path = edges[x, y]
                    parts.append(path[:-1])
                    length += np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
                i = j
            line = np.concatenate(parts)
            arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
            dt = rng.choice([0.125, 0.25, 0.375], size=80, p=[0.25, 0.5, 0.25])
            t = np.cumsum(dt) - dt[0]
            speed = rng.uniform(0.28, 0.56) * (
                0.85 + 0.36 * np.sin(0.51 * t + rng.uniform(-3, 3))
            )
            s = np.cumsum(speed * dt)
            pos = interp1d(arc, line, axis=0)(s)
            # Угол обзора не обязан совпадать с направлением движения.
            f = gaussian_filter1d(pos, 3, axis=0, order=1)
            angle = np.unwrap(np.arctan2(f[:, 1], f[:, 0]))
            yaw = (
                gaussian_filter1d(angle, 5)
                + rng.uniform(-np.pi, np.pi)
                + 0.56 * np.sin(0.72 * t)
            )
            pitch = 0.055 + 0.16 * np.sin(0.4 * t + rng.uniform(-3, 3))
            pos[:, 2] += 0.55 + 0.023 * np.cos(t)
            seq[split].append((int(k), np.c_[pos, yaw, pitch], dt))
    for split, rows in seq.items():
        rng.shuffle(rows)
        groups, q, dt = zip(*rows, strict=True)
        poses = np.concatenate(q)
        assert np.isfinite(poses).all()
        folder = ROOT / split
        folder.mkdir(exist_ok=True)
        np.save(folder / "dt.npy", np.concatenate(dt))
        np.savez(E / (split + ".npz"), poses=poses, group=np.repeat(groups, 80))
        print(split, len(set(groups)), len(rows), len(poses))


def take():
    import cv2
    from raster import Raster, calibration, optical

    cam = Raster()
    cv2.setNumThreads(1)
    np.save(ROOT / "K.npy", calibration())
    for name in ["world", "train", "dev", "test"]:
        survey = name == "world"
        folder = ROOT / name
        folder.mkdir(exist_ok=True)
        q = np.load(E / (name + ".npz"))["poses"]
        for i, p in enumerate(q):
            out = folder / f"{i:05}.png"
            if out.exists():
                continue
            rgb, z = cam.capture(p[:3], optical(*p[3:]), survey)
            if survey:
                np.save(out.with_suffix(".npy"), z.astype("f"))
            assert cv2.imwrite(
                str(folder / "next.png"),
                rgb[:, :, ::-1],
                [cv2.IMWRITE_PNG_COMPRESSION, 1],
            )
            (folder / "next.png").replace(out)
            if i % 1000 == 999:
                print(name, i + 1, flush=True)
        print(name, len(q), "ok", flush=True)


if __name__ == "__main__":
    {"plan": plan, "render": take}[sys.argv[1]]()
