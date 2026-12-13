"""Планирование только по наблюдениям. Отдельная проверка замороженных маршрутов."""

import json
import sys

import numpy as np
from regions import RasterGraph
from scipy.ndimage import distance_transform_edt
from scipy.sparse.csgraph import dijkstra
from workspace import KNOWN, ROOT


def plan(site, version):
    h = ROOT / version / "topology" / site
    reps = np.array(json.loads((h / "graph.json").read_text())["representatives"])
    labels = np.load(h / "regions.npz")["labels"]
    z = np.load(h / "terrain.npz")
    blocked = (z["hit"] >= 2) & (z["hit"] >= z["support"])
    gap = distance_transform_edt(~blocked) * 0.1
    # Ограничиваем и концы, и промежуточные клетки. Цель не переносим в соседнюю комнату.
    for name, r in [
        ("plain", 0.0),
        ("clear", 0.45),
        ("margin", 0.45 + np.sqrt(2) * 0.05),
    ]:
        raster = RasterGraph((labels >= 0) & (gap >= r))
        nodes = raster.index[tuple(reps.T)]
        ids = np.flatnonzero(nodes >= 0)
        costs, prev = dijkstra(
            raster.graph, indices=nodes[ids], return_predecessors=True
        )
        a, b = np.where(np.triu(np.isfinite(costs[:, nodes[ids]]), 1))
        order = np.argsort(-costs[a, nodes[ids[b]]])
        pairs = np.c_[ids[a[order]], ids[b[order]]]
        paths = []
        for i, j in zip(a[order], b[order], strict=True):
            chain = [nodes[ids[j]]]
            while chain[-1] != nodes[ids[i]]:
                k = prev[i, chain[-1]]
                assert k >= 0
                chain.append(k)
            paths.append(raster.ij[chain[::-1]])
        out = np.vstack(paths) if paths else np.empty((0, 2), int)
        np.savez_compressed(
            h / (name + ".npz"),
            pairs=pairs,
            ij=out.astype("i2"),
            offset=np.cumsum([0, *map(len, paths)]),
            radius=r,
        )
        print(site, name, len(paths), flush=True)


def evaluate(site, version):
    from evaluate_transfer import alignment

    h = ROOT / version / "topology" / site
    r, t, _ = alignment(ROOT / version, site)
    nav = np.load(ROOT / site / "nav.npz")
    d = nav["d"]
    origin = np.load(h / "frame.npz")["origin"]
    report = {}
    for name in ("plain", "clear", "margin"):
        plan = np.load(h / (name + ".npz"))
        ij = plan["ij"]
        a = plan["offset"]
        if not len(ij):
            report[name] = {"issued": 0, "pass": 0}
            continue

        def value(x):
            k = np.rint(
                ((x * 0.1 + origin) @ r + t - nav["origin"]) / nav["step"]
            ).astype(int)
            inside = ((k >= 0) & (k < d.shape)).all(1)
            out = np.zeros(len(k))
            out[inside] = d[tuple(k[inside].T)]
            return out

        u, index = np.unique(ij, axis=0, return_inverse=True)
        good = value(u)[index.ravel()]
        mid = (ij[1:] + ij[:-1]) * 0.5
        mid[a[1:-1] - 1] = ij[a[1:-1] - 1]
        good[:-1] = np.minimum(good[:-1], value(mid))
        worst = np.minimum.reduceat(good, a[:-1])
        length = 0.1 * (np.diff(a) - 1)
        report[name] = {
            "issued": len(worst),
            "pass": int((worst >= 0.45).sum()),
            "first_pair": plan["pairs"][0].tolist(),
            "first_length": float(length[0]),
            "first_min": float(worst[0]),
        }
        print(site, name, report[name])
    return report


if __name__ == "__main__":
    v = sys.argv[2]
    if sys.argv[1] == "plan":
        for s in KNOWN:
            plan(s, v)
    else:
        results = {s: evaluate(s, v) for s in KNOWN}
        (ROOT / v / "routes.json").write_text(json.dumps(results, indent=2) + "\n")
