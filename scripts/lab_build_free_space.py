#!/usr/bin/env python3
"""Построить и показать карту кандидатов на проезд из RGB-D съёмки мира."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.collections import LineCollection
import networkx as nx
import numpy as np

from scripts.lab_compare_dominating_views import load_views
from uirs.maps.free_space import (candidate_reachability_graph,
                                  plan_from_occupancy, spread_reachable_positions)
from uirs.maps.occupancy import build_occupancy


def build(capture: Path, output: Path, *, voxel_m: float = 0.25,
          radius_m: float = 0.3, min_free_levels: int = 1) -> dict:
    """Сохранить 3D occupancy, 2D-классы, кандидатный граф и обзор.

    Входом служат сенсорные RGB-D и явно привилегированные GT-позы
    `evaluation`. Рёбра 2D-сетки являются геометрическими кандидатами,
    а не подтверждёнными физическими переходами виртуального youBot.
    """
    views = load_views(capture)
    occupancy = build_occupancy(views, voxel_m=voxel_m, stride=12,
                                max_depth_m=8.0)
    plan = plan_from_occupancy(occupancy, z_min_m=.2, z_max_m=1.4,
                               radius_m=radius_m, min_free_levels=min_free_levels)
    graph = candidate_reachability_graph(plan)
    output.mkdir(parents=True, exist_ok=True)
    occupancy.save(output / "occupancy3d.npz")
    np.savez_compressed(output / "free_space2d.npz", state=plan.state,
                        admissible=plan.admissible, resolution_m=plan.resolution_m,
                        origin_xy_cell=np.asarray(plan.origin_xy_cell))
    graph_data = {"nodes": [{"row": row, "column": column,
                             "xy_m": graph.nodes[row, column]["xy_m"]}
                            for row, column in sorted(graph)],
                  "edges": [{"a": list(a), "b": list(b),
                             "length_m": data["length_m"],
                             "verification": data["verification"]}
                            for a, b, data in graph.edges(data=True)]}
    with gzip.open(output / "candidate-graph.json.gz", "wt") as stream:
        json.dump(graph_data, stream)
    components = sorted((len(component) for component in nx.connected_components(graph)),
                        reverse=True)
    suggested = spread_reachable_positions(graph, 6)
    route = (nx.shortest_path(graph, suggested[0], suggested[1])
             if len(suggested) >= 2 else [])
    summary = {"capture": str(capture.resolve()), "views": len(views),
               "voxel_m": voxel_m, "robot_radius_m": radius_m,
               "height_band_m": [.2, 1.4], "min_free_levels": min_free_levels,
               "source_depth": "sensor", "pose_source": "evaluation/GT map-authoring oracle",
               "3d_occupied_cells": len(occupancy.occupied),
               "3d_free_cells": len(occupancy.free),
               "2d_observed_free_cells": int(np.count_nonzero(plan.state == 1)),
               "2d_obstacle_cells": int(np.count_nonzero(plan.state == 2)),
               "2d_unknown_cells_in_bounds": int(np.count_nonzero(plan.state == 0)),
               "robot_candidate_cells": graph.number_of_nodes(),
               "candidate_edges": graph.number_of_edges(),
               "component_sizes": components,
               "suggested_centres_xy_m": [plan.world_xy(*node) for node in suggested],
               "candidate_route_xy_m": [plan.world_xy(*node) for node in route],
               "candidate_route_length_m": max(0, len(route) - 1) * plan.resolution_m,
               "physical_traversal_verified": False}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    draw_plan(plan, graph, suggested, route, capture, output / "free-space-plan.png")
    return summary


def draw_plan(plan, graph: nx.Graph, suggested: list[tuple[int, int]],
              route: list[tuple[int, int]], capture: Path, output: Path) -> None:
    """Показать unknown, свободное, препятствия, допуск базы и камеры."""
    x0, y0 = plan.origin_xy_cell
    height, width = plan.state.shape
    extent = (x0 * plan.resolution_m, (x0 + width) * plan.resolution_m,
              y0 * plan.resolution_m, (y0 + height) * plan.resolution_m)
    fig, axis = plt.subplots(figsize=(9, 8))
    axis.imshow(plan.state, origin="lower", extent=extent,
                cmap=ListedColormap(["#d9d9d9", "#e4f4e3", "#333333"]),
                interpolation="nearest", vmin=0, vmax=2)
    lines = [[graph.nodes[a]["xy_m"], graph.nodes[b]["xy_m"]]
             for a, b in graph.edges]
    if lines:
        axis.add_collection(LineCollection(lines, colors="#2f7d52", alpha=.14,
                                           linewidths=.4))
    positions = [graph.nodes[node]["xy_m"] for node in graph]
    if positions:
        points = np.asarray(positions)
        axis.scatter(points[:, 0], points[:, 1], s=3, c="#1b944b",
                     alpha=.6, label="Допустимый центр базы")
    if route:
        points = np.asarray([plan.world_xy(*node) for node in route])
        axis.plot(points[:, 0], points[:, 1], color="#2255bb", linewidth=2,
                  label="Кандидатный маршрут")
    if suggested:
        points = np.asarray([plan.world_xy(*node) for node in suggested])
        axis.scatter(points[:, 0], points[:, 1], c="#1742a2", marker="*", s=70,
                     label="Предложенные позиции")
    for row in json.loads((capture / "observations.json").read_text()):
        pose = json.loads((capture / "evaluation" / f"{row['id']}.json").read_text())
        x, y, _, _, _, yaw = pose["actual_xyz_rpy"]
        axis.arrow(x, y, .35 * np.cos(yaw), .35 * np.sin(yaw),
                   width=.015, color="#c52a2a", length_includes_head=True)
    axis.set(title="RGB-D occupancy и кандидаты на проезд (GT-позы камеры)",
             xlabel="X мира, м", ylabel="Y мира, м")
    axis.set_aspect("equal", adjustable="box")
    if positions:
        axis.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output, dpi=140)
    plt.close(fig)


def main() -> None:
    """Построить карту для произвольной сохранённой RGB-D сессии."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--voxel-m", type=float, default=.25)
    parser.add_argument("--radius-m", type=float, default=.3)
    parser.add_argument("--min-free-levels", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(build(args.capture, args.output, voxel_m=args.voxel_m,
                           radius_m=args.radius_m,
                           min_free_levels=args.min_free_levels), indent=2))


if __name__ == "__main__":
    main()
