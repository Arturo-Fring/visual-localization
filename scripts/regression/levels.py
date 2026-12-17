"""Оценка потери информации при склейке XY на полной контрольной сети Wheel."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
from robot_profiles import CAMERA, height_status
from score import write


def graph():
    data = json.loads(Path(".lab/dust2/study/wheel-linked.json").read_text())
    g = nx.Graph()
    columns = defaultdict(list)
    for k, p in data["vertices"].items():
        columns[tuple(p[:2])].append(k)
        g.add_node(k, p=p)
    for e in data["edges"]:
        a, b = e["ends"]
        d = np.linalg.norm(np.diff(e["xyz"], axis=0), axis=1).sum()
        assert d > 0
        g.add_edge(a, b, length=d, xyz=e["xyz"])
    return g, columns, Counter(x[0] for x in data["rejected"])


def audit():
    g, columns, rejected = graph()
    c = {k: i for i, group in enumerate(nx.connected_components(g)) for k in group}
    collapse = nx.Graph(g)
    overlap = []
    for ids in columns.values():
        if len(ids) < 2:
            continue
        assert len(ids) == 2
        a, b = sorted(ids, key=lambda i: g.nodes[i]["p"][2])
        dz = g.nodes[b]["p"][2] - g.nodes[a]["p"][2]
        route = nx.shortest_path_length(g, a, b, "length") if c[a] == c[b] else None
        overlap.append((a, b, dz, route))
        collapse.add_edge(a, b, length=0)

    def reachable(graph):
        return sum(len(x) * (len(x) - 1) // 2 for x in nx.connected_components(graph))

    paths = [s for s in overlap if s[3] is not None]
    result = {
        "vertices": len(g),
        "edges": g.number_of_edges(),
        "rejected": rejected,
        "components": nx.number_connected_components(g),
        "xy_components": nx.number_connected_components(collapse),
        "false_pairs": reachable(collapse) - reachable(g),
        "columns": len(columns),
        "multiple": len(overlap),
        "height_conflict": sum(
            height_status(CAMERA + z, 0, True) == "height" for _, _, z, _ in overlap
        ),
        "separation_m": np.percentile([s[2] for s in overlap], [0, 50, 100]),
        "connected": len(paths),
        "detour_m": np.percentile([s[3] for s in paths], [0, 50, 100]) if paths else [],
        "example": max(paths, key=lambda x: x[3]) if paths else overlap[0],
    }
    write("levels", result)
    print(result)


if __name__ == "__main__":
    audit()
