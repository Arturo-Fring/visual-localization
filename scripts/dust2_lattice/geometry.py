"""Гипотезы по картам, активным подграфам и независимому банку досъёмки."""

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from common import K
from locator import solve
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

ROOT = Path(".lab/dust2")
Z = ROOT / "lattice"
MAPS = ("court", "vault")


def load(p):
    return dict(np.load(p))


class Scene:
    def __init__(self, site, *, root=ROOT, reserve="rotate"):
        self.site = site
        h = root / "topology" / site
        w = root / "field" / site
        self.f = f = load(h / "frame.npz")
        self.b = b = load(root / "atlas" / site / "clean/sparse.npz")
        self.e = e = load(w / f"new_{reserve}_1.npz")
        e["track"] = np.arange(len(e["xyz"]))
        e["view"] = e["ids"]
        self.c = b["T"][b["valid"], :, 3]
        self.unit = np.linalg.norm(np.ptp(self.c, axis=0))
        up = -np.median(b["T"][b["valid"], :, 1], axis=0)
        self.up = up / np.linalg.norm(up)
        # Двудольный граф кадр — трек, нормировка снижает голос многократно снятой стены.
        self.inc = csr_matrix(
            (np.ones(len(b["track"])), (b["view"], b["track"])),
            shape=(len(b["T"]), int(b["track"].max() + 1)),
        )
        shared = (self.inc @ self.inc.T).toarray()
        den = np.sqrt(shared.diagonal().clip(1))
        self.cov = shared / den[:, None] / den[None, :]
        self.distance = cdist(b["T"][:, :, 3], b["T"][:, :, 3]) * f["scale"]
        self.distance[:, ~b["valid"]] = np.inf
        self.visible = self.inc.tocsc()
        self.freq = np.diff(self.visible.indptr).clip(1)
        self.field = np.load(w / "forecast2.npz")["full_trees"]
        self.grid = cKDTree(np.load(w / "features.npz")["centers"][:, :2])
        lab = np.load(h / "regions.npz")["labels"]
        self.lab = lab
        self.snap = cKDTree(np.argwhere(lab >= 0) * 0.1 + f["origin"])
        self.reg = lab[lab >= 0]
        self.terrain = np.load(h / "terrain.npz")["floor"]
        self.refs = f["xyz"][f["anchor"], :2]
        self.angles = np.arctan2(
            f["rot"][f["anchor"], 1, 2], f["rot"][f["anchor"], 0, 2]
        )
        self.hist = np.load(w / "semantic.npz")["hist"]
        self.refids = np.flatnonzero(b["valid"])
        self.attr = load(w / "attributes.npz")
        assert np.array_equal(b["ids"][b["valid"]], f["ids"][f["anchor"]])

    def fit(self, p, ix, ratio, kind, order, seed=-1):
        bank = self.e if kind == "reserve" else self.b
        ids = order[: max(35, int((ratio[order] < 0.87).sum()))]
        ids = ids[np.unique(bank["track"][ix[ids]], return_index=True)[1]]
        xyz = bank["xyz"][ix[ids]].astype("f")
        cv2.setRNGSeed(443)
        sol = solve(p[ids], xyz, K)
        if sol is None:
            return
        c, r, inside, err = sol
        spread = (
            np.linalg.svd(xyz[inside] - xyz[inside].mean(0), compute_uv=False)[-1]
            / np.sqrt(len(inside))
            / self.unit
        )
        dist = np.linalg.norm(self.c - c, axis=1).min() / self.unit
        upright = -r[1] @ self.up
        if not np.isfinite(c).all() or upright < 0.85 or dist > 0.18:
            return
        f = self.f
        loc = c @ f["basis"] * f["scale"] - f["center"]
        ray = r[2] @ f["basis"]
        yaw = np.arctan2(ray[1], ray[0])
        gap, k = self.snap.query(loc[:2])
        place = int(self.reg[k])
        off, j = self.grid.query(loc[:2])
        prior = self.field[j, int(np.rint(yaw * 32 / (2 * np.pi))) % 32]
        cell = (
            np.rint((loc[:2] - f["origin"]) / 0.1)
            .astype(int)
            .clip(0, np.array(self.lab.shape) - 1)
        )
        h = loc[2] - self.terrain[tuple(cell)] - 0.55
        q = ids[inside]
        views = bank["view"][ix[q]]
        uv = p[q]
        # Площадь выпуклой оболочки позволяет различить разнесённые и локальные совпадения.
        area = cv2.contourArea(cv2.convexHull(uv.astype("f"))) / (480 * 360)
        ref = int(
            np.argmin(
                np.linalg.norm(self.refs - loc[:2], axis=1)
                + 2 * (1 - np.cos(yaw - self.angles))
            )
        )
        return {
            "site": self.site,
            "kind": kind,
            "seed": seed,
            "n": len(q),
            "err": err,
            "safe": bool(spread >= 0.001 and len(q) >= 10),
            "spread": float(spread),
            "near": float(dist),
            "upright": float(upright),
            "xy": loc[:2].tolist(),
            "yaw": float(yaw),
            "gap": float(gap),
            "place": place,
            "off": float(off),
            "prior": float(prior),
            "height": float(abs(h)),
            "area": float(area),
            "ref": ref,
            "views": len(np.unique(views)),
            "ratio": float(np.median(ratio[q])),
            "fraction": len(q) / len(ids),
            "q": q.tolist(),
            "idx": ix[q].tolist(),
        }

    def propose(self, p, indices, ratios):
        ix, alt = indices
        ratio, other = ratios
        order = np.argsort(ratio)
        out = [
            self.fit(p, ix, ratio, "global", order),
            self.fit(p, alt, other, "reserve", np.argsort(other)),
        ]
        # Два независимых способа получения локальных подзадач при одном и том же бюджете.
        tr = self.b["track"][ix]
        votes = np.bincount(
            tr, weights=(1 - ratio) ** 2 / self.freq[tr], minlength=len(self.freq)
        )
        score = self.inc @ votes
        view = self.b["view"][ix]
        for kind in ("cov", "spatial"):
            v = score.copy()
            for _ in range(2):
                seed = int(v.argmax())
                if v[seed] <= 0:
                    break
                kernel = self.cov[seed] if kind == "cov" else -self.distance[seed]
                top = np.argsort(-kernel)[:24]
                v[top] = 0
                sub = order[np.isin(view[order], top)]
                if len(sub) >= 6:
                    out.append(self.fit(p, ix, ratio, kind, sub, seed))
        return [v for v in out if v is not None]


def init():
    global scenes
    cv2.setNumThreads(1)
    scenes = [Scene(s) for s in MAPS]


def infer(features):
    return [
        h
        for j, s in enumerate(scenes)
        for h in s.propose(
            features["p"],
            features["ix"][2 * j : 2 * j + 2],
            features["ratio"][2 * j : 2 * j + 2],
        )
    ]


def block(args):
    tag, start = args
    path = Z / tag
    out = []
    for i in range(start, start + 25):
        with np.load(path / "matches" / f"{i:05}.npz") as data:
            x = {k: data[k] for k in ("ix", "ratio", "p")}
        t = time.perf_counter()
        rows = infer(x)
        out.append({"h": rows, "ms": 1000 * (time.perf_counter() - t)})
    return out


if __name__ == "__main__":
    with Pool(8, initializer=init) as pool:
        for tag in sys.argv[1:]:
            t = time.perf_counter()
            result = []
            for chunk in pool.imap(block, [(tag, i) for i in range(0, 1200, 25)]):
                result.extend(chunk)
                if len(result) % 300 == 0:
                    print(
                        tag, len(result), round(time.perf_counter() - t, 1), flush=True
                    )
            (Z / tag / "geometry.json").write_text(json.dumps(result, allow_nan=False))
