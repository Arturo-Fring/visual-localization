"""Вторичный опыт. Тот же граф, но пути тяготеют к середине обследованной полосы."""

import json

import numpy as np
from frame import CELL, HALF, H
from regions import RasterGraph
from scipy import ndimage as nd


def run():
    graph = json.loads((H / "graph.json").read_text())
    z = dict(np.load(H / "regions.npz"))
    state = z["states"]
    reps = graph["representatives"]
    for mask, tag in [(state >= 0, "band"), (z["labels"] >= 0, "area_margin")]:
        clearance = nd.distance_transform_edt(mask) * CELL
        for distance in [CELL, HALF, 2 * HALF]:
            cost = 1 + (distance / np.maximum(CELL, clearance)) ** 2
            for edge in graph["links"]:
                i, j = edge["a"], edge["b"]
                g = RasterGraph((state == i) | (state == j), cost)
                p = g.path(g.snap(reps[i]), g.snap(reps[j]))
                w = cost[tuple(p.T)]
                edge.update(
                    path=p.tolist(),
                    cost=float(CELL * (w[1:] + w[:-1]).sum() / 2),
                    length=(len(p) - 1) * CELL,
                )
            (H / f"{tag}_{distance}.json").write_text(json.dumps(graph) + "\n")


if __name__ == "__main__":
    run()
