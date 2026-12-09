#!/usr/bin/env python3
"""Построить кандидатный физический граф из собственной RGB-D съёмки."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.lab_compare_dominating_views import load_views
from uirs.maps.free_space import (candidate_reachability_graph,
                                  plan_from_occupancy, spread_reachable_positions)
from uirs.maps.occupancy import build_occupancy


def main() -> None:
    """Показать явную последовательность операций без большого Workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    views = load_views(args.capture)
    occupancy = build_occupancy(views, voxel_m=.25, stride=12)
    plan = plan_from_occupancy(occupancy, radius_m=.3,
                               z_min_m=.2, z_max_m=1.4)
    graph = candidate_reachability_graph(plan)
    centres = spread_reachable_positions(graph, 4)
    print("Свободных 3D клеток:", len(occupancy.free))
    print("Кандидатных центров:", graph.number_of_nodes())
    print("Кандидатных рёбер:", graph.number_of_edges())
    print("Предложенные XY, м:", [plan.world_xy(*node) for node in centres])
    print("Переходы ещё требуют проверки движения youBot в Gazebo")


if __name__ == "__main__":
    main()
