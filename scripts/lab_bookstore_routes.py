#!/usr/bin/env python3
"""Подготовить раздельные маршруты youBot через проходы Bookstore."""
import argparse
import hashlib
import json
from itertools import pairwise
from pathlib import Path
import math

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".lab/bookstore-drive"
WORLD = ROOT / ".lab/sources/worlds/aws-bookstore/worlds/bookstore.world"
GRID = ROOT / "docs/lab_evidence/2026-12-10/scenes/aws-bookstore-reference/collision-control/collision-comparison.npz"

# Точки управления проездом. Ни одна из них не является узлом визуальной карты.
NORTH = (-3.125, 5.375)
NORTH2 = (-1.125, 5.875)
WEST_AISLE = (-3.625, 2.125)
EAST_AISLE = (1.375, 2.375)
HUB = (-.125, -.625)
SOUTH_WEST = (-4.375, -2.875)
SOUTH_EAST = (3.375, -3.375)
SOUTH = (.625, -5.875)
ROUTES = {
    "survey": [(SOUTH_WEST, 0), (HUB, math.pi / 2), (SOUTH, -math.pi / 2),
               (SOUTH_EAST, 0), (HUB, math.pi), (WEST_AISLE, math.pi),
               (EAST_AISLE, 0), (NORTH, math.pi / 2), (NORTH2, 0)],
    "dev": [(EAST_AISLE, math.pi), (NORTH2, math.pi / 2), (NORTH, math.pi),
            (WEST_AISLE, 0), (HUB, -math.pi / 2), (SOUTH_EAST, 0), (HUB, math.pi),
            (SOUTH_WEST, math.pi)],
    "eval": [(NORTH, 0), (NORTH2, -math.pi / 2), (EAST_AISLE, -math.pi / 2),
             (WEST_AISLE, math.pi), (HUB, -math.pi / 2), (SOUTH, math.pi),
             (HUB, math.pi / 2), (SOUTH_EAST, 0)],
}
GRAPH_PASS = [(NORTH2, math.pi), (EAST_AISLE, math.pi), (HUB, 0), (SOUTH_WEST, 0),
              (WEST_AISLE, -math.pi / 2), (HUB, 0), (SOUTH_EAST, math.pi)]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(graph_pass=False):
    grid = np.load(GRID)
    valid = grid["rgbd_candidate"] & ~grid["collision_inflated"]
    scale = float(grid["resolution_m"])
    origin = grid["origin_xy_cell"]
    free = {tuple(cell) for cell in np.argwhere(valid)}

    def cell(xy):
        return tuple((np.floor(np.asarray(xy) / scale).astype(int) - origin)[::-1])

    def center(ij):
        return tuple((np.asarray(ij[::-1]) + origin + .5) * scale)

    adjacency = nx.Graph()
    adjacency.add_nodes_from(sorted(free))
    for i, j in sorted(free):
        for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
            other = i + di, j + dj
            if other in free and (not (di and dj) or {(i + di, j), (i, j + dj)} <= free):
                adjacency.add_edge((i, j), other, length=math.hypot(di, dj))

    def clear(a, b):
        a, b = np.array(center(a)), np.array(center(b))
        return all(cell(p) in free for p in np.linspace(a, b, max(2, int(np.linalg.norm(a-b)/.02)+2)))

    component = max(nx.connected_components(adjacency), key=len)
    OUT.mkdir(parents=True, exist_ok=True)
    by_name = {}
    routes = {"graph": GRAPH_PASS} if graph_pass else ROUTES
    for name, goals in routes.items():
        resolved = [(min(component, key=lambda a: (math.dist(center(a), xy), a)), yaw) for xy, yaw in goals]
        points = [[*center(resolved[0][0]), resolved[0][1]]]
        for (prev, _), (target, yaw) in pairwise(resolved):
            route = nx.shortest_path(adjacency, prev, target, weight="length")
            while len(route) > 1:
                last = max(i for i in range(1, len(route)) if clear(route[0], route[i]))
                points.append([*center(route[last]), yaw])
                route = route[last:]
        length = sum(math.dist(a[:2], b[:2]) for a, b in pairwise(points))
        by_name[name] = {"waypoints": points, "length_m": length}
        print(name, round(length, 2), len(points), points)
    proof = OUT / ("routes-graph.json" if graph_pass else "routes.json")
    proof.write_text(json.dumps({"source_hashes": {str(p): sha(p) for p in (WORLD, GRID)},
                                 "routes": by_name}, indent=2) + "\n")
    for name, route in by_name.items():
        speed = .2
        duration = min(295, math.ceil(route["length_m"] / speed + 5.1 * (len(route["waypoints"]) - 1) + 32))
        config = {"run_id": f"bookstore_{name}", "route_id": name, "certificate": str(proof),
                  "certificate_sha256": sha(proof), "speed": speed, "record_seconds": duration,
                  "world_path": str(WORLD), "world_sha256": sha(WORLD),
                  "model_paths": [str(WORLD.parent.parent / "models")],
                  "resource_paths": [str(WORLD.parent.parent)], "rgbd": True}
        (OUT / f"{name}.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-pass", action="store_true", help="отдельный оценочный проезд для графовой локализации")
    prepare(parser.parse_args().graph_pass)
