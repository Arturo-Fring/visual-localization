"""Только симулятор. Сеть Wheel задаёт размещение датчика, файл истины отделён."""

import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from robot_profiles import CAMERA

ROOT = Path(".lab/survey_lab/joint/wheel")


def plan():
    import networkx as nx
    from levels import graph

    from scripts.dust2_routes.planner import Network

    g, cols, _ = graph()
    rng = np.random.default_rng(181226)
    stations = []
    covered = set()
    for i in rng.permutation(list(g)):
        if i not in covered:
            covered.update(
                nx.single_source_dijkstra_path_length(
                    g, i, cutoff=1.65, weight="length"
                )
            )
            stations.append(i)
    rng.shuffle(stations)
    ref = np.array([g.nodes[i]["p"] for i in stations])
    queries = []

    def add(p, heading, group):
        queries.append([*p, heading, rng.uniform(-0.06, 0.22), group])

    for key in rng.permutation(list(g))[::10]:
        add(g.nodes[key]["p"], rng.uniform(-np.pi, np.pi), 0)
    for ids in cols.values():
        if len(ids) > 1:
            heading = rng.uniform(-np.pi, np.pi)
            for k in sorted(ids, key=lambda i: g.nodes[i]["p"][2]):
                add(g.nodes[k]["p"], heading, 1)
    net = Network(json.loads(Path(".lab/dust2/study/wheel-linked.json").read_text()))
    for t, route in enumerate(net.survey(12)):
        xyz = np.vstack([net.edges[a, b][:-1] for a, b in itertools.pairwise(route)])
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]
        for s in np.arange(0.17, arc[-1] - 0.12, 0.36):
            p = np.array([np.interp(s, arc, x) for x in xyz.T])
            v = xyz[np.searchsorted(arc, s + 0.1)] - xyz[np.searchsorted(arc, s - 0.1)]
            add(p, np.arctan2(v[1], v[0]) + 0.31 * np.sin(s), t + 2)
    q = np.array(queries)
    q[:, 2] += CAMERA
    ref[:, 2] += CAMERA
    (ROOT / "eval").mkdir(parents=True, exist_ok=True)
    np.savez(ROOT / "eval/input.npz", ref=ref, q=q, station=stations)
    np.savez(ROOT / "sensor.npz", n=len(ref), group=q[:, 5].astype(int))
    print(len(covered), len(ref), len(q), np.bincount(q[:, 5].astype(int)))


def render():
    import time

    from raster import Raster, optical

    data = np.load(ROOT / "eval/input.npz")
    cam = Raster()
    t = time.perf_counter()
    for folder in ("rgb", "z", "query"):
        (ROOT / folder).mkdir(exist_ok=True)

    def photo(folder, i, rgb):
        if not cv2.imwrite(
            str(ROOT / folder / f"{i:06}.png"),
            rgb[:, :, ::-1],
            [cv2.IMWRITE_PNG_COMPRESSION, 1],
        ):
            raise OSError(i)

    for i, p in enumerate(data["ref"]):
        zfile = ROOT / "z" / f"{i:06}.npy"
        if zfile.exists():
            continue
        images = []
        for j in range(7):
            rgb, z = cam.capture(
                p, optical(j * np.pi / 3, 0.27 if j < 6 else np.pi / 2)
            )
            if j < 6:
                photo("rgb", 6 * i + j, rgb)
            images.append(np.rint(np.where(z < 20, z, 0) * 1000).astype("u2"))
        np.save(zfile, images)
        if i % 100 == 0:
            print(i, round(time.perf_counter() - t, 1), flush=True)
    for i, row in enumerate(data["q"]):
        rgb, _ = cam.capture(row[:3], optical(*row[3:5]), False)
        photo("query", i, rgb)


def cache():
    """Пакетный авторский XFeat, тот же формат, что у vision.features."""
    import torch
    from inputs import ROOT as lab
    from modules.xfeat import XFeat

    model = XFeat(top_k=512)
    cv2.setNumThreads(1)
    n = int(np.load(ROOT / "sensor.npz")["n"])
    for folder, count, role in [
        ("rgb", 6 * n, "map"),
        ("query", len(np.load(ROOT / "sensor.npz")["group"]), "query"),
    ]:
        target = lab / "cache/xfeat/wheel" / role
        target.mkdir(parents=True, exist_ok=True)
        for start in range(0, count, 16):
            ids = [
                i
                for i in range(start, min(count, start + 16))
                if not (target / f"{i}.npz").exists()
            ]
            if not ids:
                continue
            rgb = np.stack(
                [cv2.imread(str(ROOT / folder / f"{i:06}.png")) for i in ids]
            )
            import time

            tick = time.perf_counter()
            feats = model.detectAndCompute(torch.from_numpy(rgb).permute(0, 3, 1, 2))
            for i, h in zip(ids, feats, strict=True):
                np.savez(
                    target / f"{i}.npz",
                    p=h["keypoints"].cpu().numpy(),
                    d=h["descriptors"].cpu().numpy().astype("e"),
                    seconds=(time.perf_counter() - tick) / len(ids),
                )
            if start % 800 == 0:
                print(folder, start, flush=True)


if __name__ == "__main__":
    {"plan": plan, "render": render, "cache": cache}[sys.argv[1]]()
