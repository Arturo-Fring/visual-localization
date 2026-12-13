"""Матрицы признаков кандидатов и типизированные связи между соседними слоями."""

import json
import sys
import time

import numpy as np
from geometry import MAPS, ROOT, Scene, Z
from scipy.spatial.distance import cdist
from sequence_graph import KINDS, schedule

BLOCKS = {
    "basic": "bias log_n err spread near upright height area views ratio fraction reserve local_fit",
    "mask": "inside gap",
    "field": "prior off",
    "visual": "salad local",
    "semantic": "hist",
    "time": "age duration",
    "metric": "speed angle",
    "edge": "overlap cov adjacency",
    "competition": "votes difference",
}
NAMES = " ".join(BLOCKS.values()).split()
MAX = 48


def describe(h):
    return [
        1,
        np.log(h["n"]),
        h["err"],
        np.log1p(1000 * h["spread"]),
        h["near"],
        h["upright"],
        h["height"],
        np.sqrt(h["area"]),
        np.log(h["views"]),
        h["ratio"],
        h["fraction"],
        h["kind"] == "reserve",
        h["kind"] in ("cov", "spatial"),
        h["cell"] >= 0,
        h["gap"],
        h["prior"],
        h["off"],
        h["salad"],
        h["local"],
        h["hist"],
        h["age"],
        h["seconds"],
    ]


class Links:
    def __init__(self, scenes):
        self.maps = scenes
        self.adj = {}
        for s, m in scenes.items():
            adj = np.eye(len(m.attr["xy"]), dtype=bool)
            a, b = m.attr["edges"].T
            adj[a, b] = adj[b, a] = 1
            self.adj[s] = adj
        self.prev = []
        self.history = []

    def step(self, rows, dt):
        self.history = [dt] + self.history[:2]
        for h in rows:
            h["seconds"] = sum(self.history[: h["age"]])
        x = np.zeros((MAX, len(NAMES)))
        meta = np.zeros((MAX, 11))
        for j, h in enumerate(rows):
            meta[j] = [
                h["n"],
                tuple(self.maps).index(h["site"]),
                *h["xy"],
                h["place"],
                KINDS.index(h["kind"]),
                h["age"],
                h["safe"],
                h["root"],
                h["cell"],
                h["gap"],
            ]
        for site, m in self.maps.items():
            ids = [j for j, h in enumerate(rows) if h["site"] == site]
            if not ids:
                continue
            local = [rows[j] for j in ids]
            old = [h for h in self.prev if h["site"] == site]
            pos = meta[ids, 2:4]
            near = cdist(pos, pos) <= 0.25
            count = meta[ids, 0]
            x[ids, -2] = np.log(near.sum(1))
            x[ids, -1] = np.log(count) - np.log(np.where(near, 1, count[None]).max(1))
            for j in ids:
                h = rows[j]
                h["tracks"] = (
                    set(m.b["track"][h["idx"]])
                    if h["kind"] != "reserve"
                    else set(-1 - np.asarray(h["idx"]))
                )
                row = describe(h)
                x[j, : len(row)] = row
            if not old:
                continue
            # Мягкие характеристики скорости и вращения, без запрета на перенос.
            ds = cdist(pos, [h["xy"] for h in old])
            turn = np.subtract.outer([h["yaw"] for h in local], [h["yaw"] for h in old])
            k = ds.argmin(1)
            x[ids, -7] = np.log1p(ds.min(1) / dt)
            x[ids, -6] = (
                np.abs(np.angle(np.exp(1j * turn[np.arange(len(ids)), k]))) / dt
            )
            a = m.refids[[h["ref"] for h in local]]
            b = m.refids[[h["ref"] for h in old]]
            x[ids, -4] = m.cov[a[:, None], b].max(1)
            x[ids, -3] = self.adj[site][
                meta[ids, 4].astype(int)[:, None], [h["place"] for h in old]
            ].any(1)
            for j, h in zip(ids, local, strict=True):
                x[j, -5] = max(
                    len(h["tracks"] & o["tracks"]) / np.sqrt(h["n"] * o["n"])
                    for o in old
                )
        self.prev = rows
        return x, meta


def pack(split, scenes):
    timings = []
    dest = Z / split
    dest.mkdir(exist_ok=True)
    for i in range(len(schedule(split))):
        rows = json.loads((Z / f"{split}{i:02}.json").read_text())
        model = Links(scenes)
        xx = []
        mm = []
        for row in rows:
            t = time.perf_counter()
            x, m = model.step(row["h"], row["dt"])
            timings.append([row["ms"], 1000 * (time.perf_counter() - t)])
            xx.append(x)
            mm.append(m)
        np.savez(
            dest / f"{i:02}.npz", x=np.array(xx, "f"), m=mm, dt=[r["dt"] for r in rows]
        )
    np.save(dest / "ms.npy", timings)


def truth(split):
    # Только оценщик переводит контрольные позы в локальные координаты карт.
    targets = {}
    y = []
    for clip in schedule(split):
        for tag, i in clip:
            if tag not in targets:
                site = tag.removeprefix("new2").removeprefix("new").split("/")[-1]
                if site not in MAPS:
                    targets[tag] = np.tile([-1, 0, 0, -1, 1], (1200, 1))
                    y.append(targets[tag][i])
                    continue
                h = ROOT / "topology" / site
                b = np.load(h / "eval/physical.npz")
                if tag.startswith("new"):
                    p = np.load(Z / tag / "eval/poses.npy")
                    xy = (p[:, :2] - b["translation"]) @ b["rot"].T / b["scale"]
                else:
                    xy = np.load(ROOT / tag / "eval/probes.npz")["xy"][1152:]
                ij = np.rint((xy - np.load(h / "frame.npz")["origin"]) / 0.1).astype(
                    int
                )
                labels = np.load(h / "regions.npz")["labels"]
                assert (ij >= 0).all() and (ij < np.array(labels.shape)).all()
                place = labels[tuple(ij.T)]
                targets[tag] = np.c_[
                    np.full(len(xy), MAPS.index(site)),
                    xy,
                    place,
                    np.full(len(xy), b["scale"]),
                ]
            y.append(targets[tag][i])
    assert len(y) == 150 * len(schedule(split))
    np.save(Z / split / "truth.npy", y)


if __name__ == "__main__":
    scenes = {s: Scene(s) for s in MAPS}
    for split in sys.argv[1:]:
        pack(split, scenes)
        truth(split)
        print(split, flush=True)
