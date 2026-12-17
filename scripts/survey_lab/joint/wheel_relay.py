"""Адаптер существующих Mapper, Tracker и Fresh к сенсорному банку Wheel."""

import json
import sys
import time
from functools import lru_cache
from types import SimpleNamespace

import cv2
import numpy as np
from visual import Pose
from wheel_map import ROOT, Wheel, geometry, plan

CACHE = ROOT / "relay"


def build():
    """Общие опорные точки, внепризнаковые пробы и калибровка шести направлений."""
    f = Wheel()
    ys, xs = np.mgrid[6:360:12, 6:480:12]
    rays = np.c_[xs.ravel(), ys.ravel(), np.ones(xs.size)] @ np.linalg.inv(f.K).T
    directions = np.stack([rays @ r for r in f.rots[:6]])
    probes = np.empty((len(f.files), len(rays), 3), "f")
    color = np.empty(probes.shape[:2], "u1")
    for j, path in enumerate(f.files):
        z = f.depth(j)[ys, xs].ravel()
        probes[j] = directions[j % 6] * z[:, None]
        color[j] = cv2.imread(str(path), 0)[ys, xs].ravel()
    np.savez(CACHE / "surface.npz", probes=probes, luma=color)
    counts = []
    points = []
    for path in sorted(CACHE.glob("rgb-?????.npz")):
        with np.load(path) as a:
            z = a["z"]
            x = np.c_[a["p"], np.ones(len(z))] @ np.linalg.inv(f.K).T * z[:, None]
            for part in np.split(x, np.cumsum(a["counts"])[:-1]):
                points.append(part @ f.rots[len(counts) % 6])
                counts.append(len(part))
    assert len(counts) == len(f.files)
    np.savez(
        CACHE / "points.npz",
        xyz=np.vstack(points).astype("f"),
        off=np.r_[0, np.cumsum(counts)],
    )


def mapper(m):
    from scipy.spatial import cKDTree
    from solve import Mapper
    from transport import Surface

    obj = Mapper.__new__(Mapper)
    obj.K = Wheel().K
    with np.load(CACHE / "surface.npz") as a:
        obj.probes = a["probes"]
        obj.luma = a["luma"].astype("f")
    z = np.linalg.norm(obj.probes, axis=2)
    obj.inside = (z < 16) & (z > 0.25)
    with np.load(CACHE / "points.npz") as a:
        obj.xyz, obj.off = a["xyz"], a["off"]
    P, C = m["P"], m["C"]
    obj.graph = [{j: Pose()} for j in range(len(P))]
    for i, j in sorted(cKDTree(P).query_pairs(4.5)):
        if C[i] == C[j]:
            obj.graph[i][j] = Pose(t=P[j] - P[i])
            obj.graph[j][i] = obj.graph[i][j].inv()
    surface = Surface(
        obj.graph, SimpleNamespace(probes=obj.probes.reshape(len(P), -1, 3), K=obj.K)
    )
    return obj, surface


def decoder(m):
    from online import Localizer
    from relations import Geometry

    loc = Localizer.__new__(Localizer)
    loc.key = "world"
    loc.mapper, surface = mapper(m)
    loc.address_graph = loc.mapper.graph
    loc.geo = Geometry(loc.address_graph)
    loc.configure(surface=surface)
    return loc


def pose(station, center, R, view, n, score):
    """Формат Joint. Глобального смещения станции в ответе нет."""
    from transport import orientation

    if view < 0:
        view = 6 * station
    mat = orientation(view % 6 * np.pi / 3, 0.27)
    T = np.eye(4)
    T[:3, :3] = mat @ R.T
    T[:3, 3] = mat @ center
    return {"j": int(view), "T": T.tolist(), "n": int(n), "score": float(score)}


def answer(loc, gray, p, pairs, dt):
    return unpack(loc, loc.observe(gray, p, pairs, dt))


def unpack(loc, h):
    candidates = []
    for (row, detail), score in zip(
        loc.trace["branches"], loc.trace["score"], strict=True
    ):
        proposal = pose(int(row[0]), row[3:6], detail[2], int(row[1]), row[8], score)
        proposal.update(
            age=int(row[22]),
            union=bool(row[2]),
            photo=float(row[20]),
            rank=int(row[16]),
        )
        candidates.append(proposal)
    if h is None:
        return None, candidates, "unknown"
    j = loc.trace["winner"]
    view = candidates[j]["j"] if j is not None else -1
    best = pose(
        h["station"],
        h["xyz"],
        loc.trace["rotation"],
        view,
        h["inliers"],
        h["confidence"] or 0,
    )
    return best, candidates, h["source"]


def queries():
    with np.load(CACHE / "pairs.npz") as data:
        pairs = dict(data)
    for k, path in enumerate(sorted(CACHE.glob("query-?????.npz"))):
        with np.load(path) as data:
            for j, p in enumerate(np.split(data["p"], np.cumsum(data["counts"])[:-1])):
                i = k * 32 + j
                yield i, p, {key: v[i] for key, v in pairs.items()}


def run(m, tag, independent=False):
    import torch

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    loc = decoder(m)
    f = Wheel(True)
    groups = np.load(ROOT / "sensor.npz")["group"]
    tick = time.monotonic()
    dest = CACHE / (tag + ".jsonl")
    with dest.with_suffix(".tmp").open("w") as log:
        for i, p, pairs in queries():
            if independent and i % 10:
                continue
            if independent or groups[i] < 2 or groups[i] != groups[i - 1]:
                loc.reset()
            gray = cv2.imread(str(f.files[i]), 0)
            h, candidates, reason = answer(loc, gray, p, pairs, 0.72)
            print(
                json.dumps(
                    {"fresh": h, "h": candidates, "reason": reason}, allow_nan=False
                ),
                file=log,
            )
            if i % 500 == 0:
                print(i, round(time.monotonic() - tick), flush=True)
    assert i + 1 == len(groups)
    dest.with_suffix(".tmp").replace(dest)


class Descriptors:
    """Выборка только найденных опор с диска, без копии полной базы в памяти."""

    @staticmethod
    @lru_cache(12)
    def block(start):
        from pairs import padded

        with np.load(CACHE / f"rgb-{start:05}.npz") as a:
            return [
                padded(d, 400) for d in np.split(a["d"], np.cumsum(a["counts"])[:-1])
            ]

    def __getitem__(self, views):
        import torch

        bank = [self.block(j - j % 32)[j % 32] for j in views.flatten().tolist()]
        return torch.from_numpy(np.stack(bank).reshape(*views.shape, 400, 128))


class WheelFresh:
    """Один непрерывный поток BGR 480×360. Для новой серии вызвать reset."""

    def __init__(self):
        import torch
        from encode import model
        from pairs import Retrieval

        self.loc = decoder(geometry("checked"))
        self.loc.model = model(False, device="cpu")
        self.loc.index = Retrieval.__new__(Retrieval)
        vectors = []
        for path in sorted(CACHE.glob("rgb-?????.npz")):
            with np.load(path) as a:
                vectors.append(a["vec"])
        self.loc.index.vec = torch.from_numpy(np.vstack(vectors))
        self.loc.index.desc = Descriptors()

    def reset(self):
        self.loc.reset()

    def step(self, image, dt, target):
        out = self.loc.step(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), dt)
        h, _, reason = unpack(self.loc, out)
        return dict(plan(h, target), decision=reason, pose=h)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    elif sys.argv[1] == "predict":
        run(geometry("checked"), "predictions")
    elif sys.argv[1] == "single":
        run(geometry("checked"), "single", independent=True)
    elif sys.argv[1] == "guide":
        image = cv2.imread(sys.argv[2])
        if image is None:
            raise OSError(sys.argv[2])
        print(json.dumps(WheelFresh().step(image, 0.72, int(sys.argv[3]))))
    elif sys.argv[1] == "route":
        i, target = map(int, sys.argv[2:4])
        h = json.loads((CACHE / "predictions.jsonl").read_text().splitlines()[i])[
            "fresh"
        ]
        print(plan(h, target, *sys.argv[4:]))
