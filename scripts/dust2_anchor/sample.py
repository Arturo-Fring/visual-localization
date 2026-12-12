"""Дизайн карты, раздельная съёмка и изолированные метки оценки."""

import hashlib
import heapq
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from raster import OUT, RAW, Raster, calibration, optical


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def distances(a, start):
    d = np.full(len(a), np.inf)
    d[start] = 0
    q = [(0, start)]
    while q:
        cost, u = heapq.heappop(q)
        if cost > d[u]:
            continue
        for v, w in a[u].items():
            if cost + w < d[v]:
                d[v] = cost + w
                heapq.heappush(q, (d[v], v))
    return d


def plan():
    source = OUT.parent / "global-audit-connected.json"
    audit = json.loads(source.read_text())
    survey = json.loads(
        (OUT.parent / "global-survey/simulation/survey.json").read_text()
    )
    all_edges = {}
    for e in audit["edges"]:
        u, v = e["ends"]
        all_edges.setdefault(u, []).append(v)
        all_edges.setdefault(v, []).append(u)
    ids = [survey["nodes"]["N05"]["vertex"]]
    seen = set(ids)
    for u in ids:
        for v in all_edges[u]:
            if v not in seen:
                ids.append(v)
                seen.add(v)
    index = {u: i for i, u in enumerate(ids)}
    xyz = np.array([audit["vertices"][u] for u in ids])
    assert len(np.unique(xyz[:, :2], axis=0)) == len(ids)
    graph = [{} for _ in ids]
    edges = []
    for e in audit["edges"]:
        if e["ends"][0] not in seen:
            continue
        u, v = map(index.get, e["ends"])
        graph[u][v] = graph[v][u] = np.linalg.norm(xyz[u] - xyz[v])
        edges.append((u, v, e["xyz"]))
    cross = [n for n, node in survey["nodes"].items() if node["vertex"] in seen]
    prev = xyz[[index[survey["nodes"][n]["vertex"]] for n in cross]]
    valid = (
        np.linalg.norm(xyz[:, None, :2] - prev[None, :, :2], axis=2).min(1)
        >= 0.65 - 1e-6
    )
    centers = [0]
    dist = [distances(graph, 0)]
    while np.min(dist, axis=0).max() > 3:
        centers.append(int(np.argmax(np.min(dist, axis=0))))
        dist.append(distances(graph, centers[-1]))
    labels = np.argmin(dist, axis=0)
    stations = [int(np.flatnonzero(valid)[0])]
    near = distances(graph, stations[0])
    while len(stations) < 72:
        stations.append(int(np.argmax(near * valid)))
        near = np.minimum(near, distances(graph, stations[-1]))
    out = {
        "xyz": xyz.tolist(),
        "edges": [[u, v] for u, v, _ in edges],
        "centers": centers,
        "labels": labels.tolist(),
        "stations": stations,
        "cross": cross,
        "audit": sha(source),
        "gltf": sha(RAW / "de_dust2.gltf"),
        "bin": sha(RAW / "de_dust2.bin"),
        "K": calibration().tolist(),
    }
    print(len(ids), len(edges), len(centers), np.bincount(labels), near.max())
    write(OUT / "map.json", out)
    poses = []
    for j, u in enumerate(stations):
        for i in range(12):
            poses.append(
                {
                    "center": (xyz[u] + [0, 0, 0.55]).tolist(),
                    "yaw": i * 30,
                    "pitch": 4,
                    "station": j,
                    "node": int(labels[u]),
                }
            )
    write(OUT / "survey.json", poses)
    rng = np.random.default_rng(128013)
    queries = []
    for n in rng.permutation(len(edges)):
        u, v, poly = edges[n]
        t = rng.uniform(0.15, 0.85)
        ground = np.array(
            [np.interp(t, np.linspace(0, 1, len(poly)), col) for col in zip(*poly)]
        )
        sep = np.linalg.norm(xyz[stations, :2] - ground[:2], axis=1).min()
        if sep < 0.55:
            continue
        node = labels[np.argmin(np.linalg.norm(xyz[:, :2] - ground[:2], axis=1))]
        queries.append(
            {
                "center": (ground + [0, 0, rng.uniform(0.50, 0.60)]).tolist(),
                "edge": [u, v],
                "yaw": rng.uniform(0, 360),
                "pitch": rng.uniform(-6, 12),
                "sep": sep,
                "node": int(node),
            }
        )
    print("eligible", len(queries))
    assert len(queries) > 400
    for name, q in [("dev", queries[:240]), ("test", queries[240:880])]:
        write(OUT / f"{name}_truth.json", q)
    cross_gt = []
    for n in cross:
        info = survey["observations"][n]
        for ix in info["indices"]:
            key = f"{info['role']}_{ix:03}"
            base = OUT.parent / "global-survey"
            pose = json.loads((base / f"simulation/evaluation/{key}.json").read_text())[
                "actual_xyz_rpy"
            ]
            cross_gt.append(
                {
                    "center": pose[:3],
                    "yaw": np.rad2deg(pose[-1]),
                    "node": int(labels[index[survey["nodes"][n]["vertex"]]]),
                    "src": str(base / "sensor" / info["role"] / key / "rgb.png"),
                }
            )
    write(OUT / "cross_truth.json", cross_gt)


def stress(rgb, i):
    rng = np.random.default_rng(9342 + i)
    im = cv2.GaussianBlur(rgb, (5, 5), 1.25)
    im = 255 * (im.astype("f") / 255) ** 1.35 * [1.1, 0.94, 0.81] + rng.normal(
        0, 4, rgb.shape
    )
    ok, encoded = cv2.imencode(
        ".jpg", np.uint8(im.clip(0, 255)), [cv2.IMWRITE_JPEG_QUALITY, 65]
    )
    assert ok
    return cv2.imdecode(encoded, 1)


def capture():
    cam = Raster()
    t = time.monotonic()
    seen = {}
    for split in ["survey", "dev", "test", "cross"]:
        ref = split == "survey"
        poses = json.loads(
            (OUT / ("survey.json" if ref else split + "_truth.json")).read_text()
        )
        files = []
        folder = OUT / split
        folder.mkdir(exist_ok=True)
        for i, p in enumerate(poses):
            path = folder / f"{i:04}.png"
            zpath = path.with_suffix(".npy")
            if not path.exists() or ref and not zpath.exists():
                if split == "cross":
                    path.write_bytes(Path(p["src"]).read_bytes())
                else:
                    rgb, z = cam.capture(
                        np.array(p["center"]),
                        optical(*np.deg2rad([p["yaw"], p["pitch"]])),
                        ref,
                    )
                    if ref:
                        np.save(zpath, z)
                    assert cv2.imwrite(str(path), rgb[:, :, ::-1])
            h = sha(path)
            if h in seen:
                raise ValueError((path, seen[h]))
            seen[h] = str(path)
            files.append([path.name, h, sha(zpath) if ref else None])
            if split in ["dev", "test"]:
                dest = OUT / (split + "_stress")
                dest.mkdir(exist_ok=True)
                assert cv2.imwrite(
                    str(dest / path.name), stress(cv2.imread(str(path)), i)
                )
                files[-1].append(sha(dest / path.name))
            if i % 100 == 0:
                print(split, i, round(time.monotonic() - t, 1))
        write(OUT / f"{split}_hashes.json", files)


if __name__ == "__main__":
    cv2.setNumThreads(3)
    if "plan" in sys.argv:
        plan()
    if "capture" in sys.argv:
        capture()
