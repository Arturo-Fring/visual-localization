"""Ядро локализации. Нет обращений к глубине, планам прохода и позам запроса."""

import gzip
import json
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np
from geometry import Scene
from locator import solve
from room_data import OLD, ROOT, SITES, bundle, source
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from sequence_graph import Window
from workspace import clips


class Room:
    def __init__(self, mode, site, appearance=True):
        self.site = site
        p = bundle(mode, site)
        with np.load(p / "bank.npz") as data:
            self.b = b = {
                k: data[k] for k in ("xyz", "track", "view", "cams", "ids", "rot")
            }
        self.K = np.load(p / "frame.npz")["K"]
        self.refs = b["cams"][:, :2]
        self.tree = cKDTree(self.refs)
        self.inc = csr_matrix(
            (np.ones(len(b["track"]), "f"), (b["view"], b["track"])),
            shape=(len(self.refs), b["track"].max() + 1),
        )
        self.freq = np.diff(self.inc.tocsc().indptr).clip(1)
        shared = (self.inc @ self.inc.T).toarray()
        den = np.sqrt(shared.diagonal().clip(1))
        self.cov = shared / den[:, None] / den[None, :]
        self.distance = cdist(self.refs, self.refs).astype("f")
        self.angles = np.arctan2(b["rot"][:, 1, 2], b["rot"][:, 0, 2])
        # Номер ближайшего ключевого кадра в зоне обследования. Более крупные места
        # назначаются независимо, из физического слоя при подключении карты.
        origin = self.refs.min(0) - 3
        self.f = {"origin": origin}
        ij = np.indices(
            np.ceil((self.refs.max(0) + 3 - origin) / 0.1).astype(int)
        ).transpose(1, 2, 0)
        gap, j = self.tree.query(ij * 0.1 + origin)
        self.lab = np.where(gap < 2, j, -1)
        if appearance and mode != "dust":
            with np.load(source(site) / "appearance.npz") as d:
                sel = np.searchsorted(d["ids"], b["ids"])
                np.testing.assert_array_equal(d["ids"][sel], b["ids"])
                self.vec = d["vec"][sel]
                self.hist = d["hist"][sel]
        else:
            self.vec = np.zeros((len(self.refs), 1), "f")
            self.hist = self.vec

    def propose(self, p, ix, ratio):
        # Одинаковое число локальных задач для графа совместной видимости и kNN по XY.
        return Scene.propose(self, p, (ix, None), (ratio, np.zeros(0)))

    def fit(self, p, ix, ratio, kind, order, seed=-1):
        if kind == "reserve":
            return
        b = self.b
        ids = order[: max(35, int((ratio[order] < 0.87).sum()))]
        ids = ids[np.unique(b["track"][ix[ids]], return_index=True)[1]]
        xyz = b["xyz"][ix[ids]]
        cv2.setRNGSeed(443)
        sol = solve(p[ids], xyz, self.K)
        if sol is None:
            return
        c, r, inside, err = sol
        if not np.isfinite(c).all() or -r[1, 2] < 0.85:
            return
        gap, j = self.tree.query(c[:2])
        if gap > 4:
            return
        q = ids[inside]
        hit = ix[q]
        yaw = np.arctan2(r[2, 1], r[2, 0])
        spread = np.linalg.svd(xyz[inside] - xyz[inside].mean(0), compute_uv=False)[
            -1
        ] / np.sqrt(len(q))
        ref = np.argmin(
            np.linalg.norm(self.refs - c[:2], axis=1)
            + 2 * (1 - np.cos(yaw - self.angles))
        )
        area = cv2.contourArea(cv2.convexHull(p[q].astype("f"))) / (480 * 360)
        return {
            "site": self.site,
            "kind": kind,
            "seed": int(seed),
            "n": len(q),
            "err": err,
            "spread": float(spread),
            "gap": gap,
            "height": abs(float(c[2] - b["cams"][j, 2])),
            "xy": c[:2].tolist(),
            "c": c.tolist(),
            "r": r.tolist(),
            "yaw": float(yaw),
            "area": area,
            "views": len(np.unique(b["view"][hit])),
            "ratio": float(np.median(ratio[q])),
            "fraction": len(q) / len(ids),
            "q": q.tolist(),
            "idx": hit.tolist(),
            "ref": int(ref),
        }


def generate(index):
    window = Window(maps)
    dest = out / f"{index:02}.jsonl.gz"
    with gzip.open(dest.with_suffix(".tmp"), "wt") as f:
        for tag, i in runs[index]:
            m, a, dt, folder = cache[tag]
            part = slice(*m["offset"][i : i + 2])
            p = m["p"][part]
            gray = cv2.imread(str(folder / f"{i:05}.png"), 0)
            start = time.perf_counter()
            proposals = []
            scores = []
            for j, scene in enumerate(maps.values()):
                scores.append(scene.vec @ a["vec"][i])
                proposals.extend(
                    scene.propose(p, m["ix"][part, j], m["ratio"][part, j])
                )
            if tag == "court":
                window = Window(maps)
            rows = window.extend(
                gray, proposals, p, a["hist"][i], np.concatenate(scores)
            )["h"]
            elapsed = 1000 * (time.perf_counter() - start)
            print(
                json.dumps(
                    {
                        "h": rows,
                        "ms": elapsed,
                        "dt": float(dt[i]),
                        "vpr": [[int(v.argmax()), float(v.max())] for v in scores],
                    },
                    allow_nan=False,
                ),
                file=f,
            )
    dest.with_suffix(".tmp").replace(dest)
    return index


def schedule(mode, split):
    return [[("court", i) for i in range(115)]] if mode == "dust" else clips(split)


def run(mode, split, jobs):
    global maps, out, cache, runs
    cv2.setNumThreads(1)
    runs = schedule(mode, split)
    out = ROOT / "raw" / mode / split
    out.mkdir(exist_ok=True, parents=True)
    maps = {s: Room(mode, s) for s in (["court"] if mode == "dust" else SITES)}
    cache = {}
    for s in sorted({s for seq in runs for s, _ in seq}):
        f = (OLD if split == "dev" else ROOT) / split / s
        if mode == "dust":
            app = {"vec": np.zeros((115, 1)), "hist": np.zeros((115, 1))}
            folder = source(s) / "queries"
            dt = np.ones(115)
        else:
            app = dict(np.load(f / "appearance.npz"))
            folder = f / "rgb"
            dt = np.load(f / "dt.npy")
        cache[s] = (
            dict(np.load(ROOT / "matches" / mode / split / (s + ".npz"))),
            app,
            dt,
            folder,
        )
    start = time.monotonic()
    with Pool(int(jobs)) as pool:
        for i in pool.imap_unordered(generate, range(len(runs))):
            print(mode, split, i, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
