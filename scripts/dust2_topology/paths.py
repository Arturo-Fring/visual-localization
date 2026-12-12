"""Дейкстра по компонентам областей. Вес в единицах шкалы обследования."""

import itertools
import json
import sys

import numpy as np
from regions import H
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def routes(tag="graph", support=None):
    g = json.loads((H / (tag + ".json")).read_text())
    n = len(g["parts"])
    weights = np.zeros((n, n))
    segments = {}
    for e in g["links"]:
        if support is not None and not support[tuple(np.array(e["path"]).T)].all():
            continue
        u, v = e["a"], e["b"]
        weights[u, v] = weights[v, u] = e["cost"]
        segments[u, v] = e["path"]
        segments[v, u] = e["path"][::-1]
    d, prev = dijkstra(csr_matrix(weights), return_predecessors=True)
    if support is None:
        assert np.isfinite(d).all()
    return g, d, prev, segments


def route(s, t, graph):
    g, d, prev, segments = graph
    if not (0 <= s < len(d) and 0 <= t < len(d) and np.isfinite(d[s, t])):
        raise ValueError("Нет подтверждённого пути между этими компонентами")
    path = [t]
    while path[-1] != s:
        path.append(int(prev[s, path[-1]]))
    path.reverse()
    xy = [g["representatives"][s]]
    for a, b in itertools.pairwise(path):
        assert xy[-1] == segments[a, b][0]
        xy.extend(segments[a, b][1:])
    return {
        "parts": path,
        "places": [g["parts"][j] for j in path],
        "cost": float(d[s, t]),
        "length": (len(xy) - 1) * 0.1,
        "ij": xy,
    }


if __name__ == "__main__":
    data = routes()
    if "--places" in sys.argv:
        start, goal = map(int, sys.argv[2:])
        owners = data[0]["parts"]
        candidates = [
            (data[1][a, b], a, b)
            for a, x in enumerate(owners)
            if x == start
            for b, y in enumerate(owners)
            if y == goal
        ]
        if not candidates:
            raise SystemExit("Для одного из мест нет компоненты движения")
        _, s, t = min(candidates)
    elif len(sys.argv) > 1:
        s, t = map(int, sys.argv[1:])
    else:
        s, t = map(int, np.unravel_index(data[1].argmax(), data[1].shape))
    print(json.dumps(route(s, t, data)))
