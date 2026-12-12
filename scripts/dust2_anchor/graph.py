"""Экспорт областей и свидетельств переходов. Один индекс на вершину исходной сети."""

import heapq
import json
from collections import defaultdict

import numpy as np
from score import OUT, load


def export(m):
    xyz = np.array(m["xyz"])
    labels = m["labels"]
    nodes = m["centers"]
    adj = [{} for _ in xyz]
    links = defaultdict(list)
    for u, v in m["edges"]:
        a, b = labels[u], labels[v]
        if a != b:
            links[tuple(sorted([a, b]))].append([u, v] if a < b else [v, u])
        adj[u][v] = adj[v][u] = np.linalg.norm(xyz[u] - xyz[v])
    for n, start in enumerate(nodes):
        region = {start}
        todo = [start]
        for u in todo:
            for v in adj[u]:
                if labels[v] == n and v not in region:
                    todo.append(v)
                    region.add(v)
        assert len(region) == labels.count(n)
    # Планируем по исходной сети, чтобы не срезать повороты между центрами областей.
    start, end = nodes[0], nodes[1]
    parent = {start: None}
    costs = {start: 0}
    queue = [(0, start)]
    while queue:
        cost, u = heapq.heappop(queue)
        if u == end:
            break
        if cost > costs[u]:
            continue
        for v, w in adj[u].items():
            if cost + w < costs.get(v, np.inf):
                costs[v] = cost + w
                parent[v] = u
                heapq.heappush(queue, (cost + w, v))
    path = []
    while end is not None:
        path.append(end)
        end = parent[end]
    path.reverse()
    route = []
    for i in path:
        if not route or labels[i] != route[-1]:
            route.append(labels[i])
    return {
        "audit": m["audit"],
        "centers": nodes,
        "place_edges": [{"places": k, "segments": v} for k, v in sorted(links.items())],
        "example": {"length_m": costs[path[-1]], "vertices": path, "places": route},
    }


if __name__ == "__main__":
    data = export(load("map"))
    print(
        len(data["place_edges"]), data["example"]["length_m"], data["example"]["places"]
    )
    (OUT / "graph.json").write_text(json.dumps(data, indent=1))
