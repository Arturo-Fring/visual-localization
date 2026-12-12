"""Причинная локализация на графе с визуальными и геометрическими измерениями."""

import json
import sys

import numpy as np
from frame import D, H, Map
from regions import RasterGraph
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from tracker import PASS_LENGTH, replay


class AtlasPlaces:
    def __init__(self):
        self.m = Map()
        self.z = dict(np.load(H / "regions.npz"))
        self.xy = self.m.xyz[self.m.anchor, :2]
        self.mask = self.z["labels"] >= 0
        self.snap = cKDTree(self.m.xy[self.mask])
        self.regions = self.z["labels"][self.mask]
        self.states = self.z["states"][self.mask]
        self.parents = self.z["parents"][self.mask]
        self.n = int(self.regions.max() + 1)
        self.part = self.place(self.xy)
        self.transition = self.adj()

    def place(self, x):
        return self.regions[self.snap.query(x)[1]]

    def adj(self):
        edges = json.loads((H / "graph.json").read_text())["borders"]
        a = np.eye(self.n)
        for i, j, _, _ in edges:
            a[i, j] = a[j, i] = 1
        return a

    def distances(self):
        grid = RasterGraph(self.mask)
        # Индексы дерева и RasterGraph идут в одинаковом порядке маски.
        # Округление до клетки перед поиском искажает привязку у края.
        idx = self.snap.query(self.xy)[1]
        d = np.empty((len(idx), len(idx)))
        for i in range(0, len(idx), 32):
            d[i : i + 32] = dijkstra(grid.graph, indices=idx[i : i + 32])[:, idx]
        return d

    def track(self, sim, mode, sigma, temp):
        # Состояние — опорный вид с физическим адресом. Локальный переход и малая вероятность перезапуска.
        if mode not in {"geo", "edges", "xy"} or sigma <= 0 or temp <= 0:
            raise ValueError(
                "Неверная модель перехода или неположительный параметр фильтра"
            )
        if mode == "geo":
            d = self.geo
        else:
            d = cdist(self.xy, self.xy)
        w = np.exp(-0.5 * (d / sigma) ** 2)
        if mode == "edges":
            w *= self.transition[self.part[:, None], self.part]
        # Одинаковое отсечение малых весов, без дополнительного радиуса только для геодезии.
        w[w < 1e-6] = 0
        w /= w.sum(1, keepdims=True)
        transition = csr_matrix(w.T)
        out = []
        p = None
        likelihood = np.exp((sim - sim.max(1, keepdims=True)) / temp)
        for i, l in enumerate(likelihood):
            prior = (
                np.ones(len(l)) / len(l)
                if i % PASS_LENGTH == 0
                else 0.99 * (transition @ p) + 0.01 / len(l)
            )
            p = prior * l
            p /= p.sum()
            out.append(p)
        return np.array(out)

    def fuse(self, rows, mode):
        return replay(self, rows, mode)


def run(offset=False):
    prefix = "offset_" if offset else ""
    model = AtlasPlaces()
    bank = np.load(H / "ref_salad.npy")
    with np.load(D / "clean/sparse.npz") as reference:
        # Порядок столбцов SALAD должен совпадать с порядком опорных камер Atlas.
        np.testing.assert_array_equal(
            reference["ids"][reference["valid"]], model.m.ids[model.m.anchor]
        )
    qry = np.load(H / ("offset_salad.npy" if offset else "passes_salad.npy"))
    shots = np.load(H / "shots_salad.npy")
    design = np.load(H / "shots.npz")
    sim = qry @ bank.T
    add = qry @ shots.T
    pred = {}
    prob = {}

    def retrieve(tag, indices, extra=None):
        x = model.xy[indices]
        score = sim[:, indices]
        if extra is not None:
            x = np.vstack([x, model.xy[design["station"][extra]]])
            score = np.hstack([score, add[:, extra]])
        pred[tag] = x[score.argmax(1)]

    full = np.arange(len(bank))
    retrieve("salad", full)
    rng = np.random.default_rng(116)
    for divisor in [8, 4, 2]:
        n = len(bank) // divisor
        retrieve(f"uniform{divisor}", np.linspace(0, len(bank) - 1, n, dtype=int))
        retrieve(f"random{divisor}", rng.choice(len(bank), n, replace=False))
        retrieve(f"cover{divisor}", design["order"][:n])
    budget = int(design["budget"])
    for j, key in enumerate(["directed", "random", "weak"]):
        for count in [budget // 2, budget]:
            extra = j * budget + np.arange(count)
            retrieve(f"add_{key}_{budget // count}", full, extra)
    sight = np.load(H / "sight.npz")
    score = qry @ np.load(H / "sight_salad.npy").T
    for factor in [1, 2]:
        n = budget // factor
        x = np.vstack([model.xy, model.xy[sight["station"][:n]]])
        pred[f"add_sight_{factor}"] = x[np.hstack([sim, score[:, :n]]).argmax(1)]
    model.geo = model.distances()
    for sigma, temp in [
        (0.6, 0.03),
        (0.3, 0.03),
        (1.2, 0.03),
        (0.6, 0.015),
        (0.6, 0.06),
    ]:
        for mode in ["xy", "geo", "edges"]:
            tag = f"{mode}_{sigma}_{temp}"
            p = model.track(sim, mode, sigma, temp)
            pred[tag] = model.xy[p.argmax(1)]
            mass = np.asarray(
                p
                @ csr_matrix(
                    (np.ones(len(bank)), (np.arange(len(bank)), model.part)),
                    shape=(len(bank), model.n),
                )
            )
            prob[tag] = mass.astype("f")
    rows = json.loads((H / (prefix + "pnp.json")).read_text())
    pred["pnp"] = model.fuse(rows, "single")
    for key in ["hold", "speed", "graph"]:
        pred[key] = model.fuse(rows, key)
    for key in ["landmark", "cover", "uniform", "random"]:
        subset = json.loads((H / f"{prefix}bank_{key}.json").read_text())
        pred["bank_" + key] = model.fuse(subset, "single")
        for mode in ["speed", "hold", "graph"]:
            pred[f"bank_{key}_{mode}"] = model.fuse(subset, mode)
    np.savez(H / (prefix + "pred.npz"), **pred)
    np.savez(H / (prefix + "posterior.npz"), **prob)
    np.savez(H / (prefix + "scores.npz"), sim=sim, extra=add)
    print(H, len(pred), flush=True)


if __name__ == "__main__":
    run("--offset" in sys.argv)
