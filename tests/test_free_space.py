"""Проверки геометрического допуска и кандидатного графа проезда."""

from __future__ import annotations

from uirs.maps.free_space import (candidate_reachability_graph,
                                  plan_from_occupancy, spread_reachable_positions)
from uirs.maps.occupancy import OccupancyGrid


def test_obstacle_and_unknown_block_robot_footprint() -> None:
    """Занятая и неизвестная клетка запрещают центр с радиусом 1 м."""
    free = {(x, y, 1) for x in range(5) for y in range(5)}
    occupied = {(2, 2, 1)}
    grid = OccupancyGrid(1.0, occupied, free - occupied)
    point = plan_from_occupancy(grid, z_min_m=0, z_max_m=2,
                                radius_m=0)
    robot = plan_from_occupancy(grid, z_min_m=0, z_max_m=2,
                                radius_m=1)
    x0, y0 = point.origin_xy_cell
    assert point.state[2 - y0, 2 - x0] == 2
    assert point.admissible[2 - y0, 1 - x0]
    assert not robot.admissible[2 - y0, 1 - x0]
    assert robot.state[0, 0] == 0
    graph = candidate_reachability_graph(robot)
    assert all(data["verification"] == "candidate_from_rgbd"
               for _, _, data in graph.edges(data=True))
    # При радиусе 1 м четыре угловые области могут остаться без рёбер.
    assert graph.number_of_nodes() > 0


def test_height_evidence_is_explicit() -> None:
    """Один свободный уровень не удовлетворяет требованию двух высот."""
    grid = OccupancyGrid(.5, set(), {(0, 0, 1), (1, 0, 1), (0, 0, 2)})
    plan = plan_from_occupancy(grid, z_min_m=.5, z_max_m=1.5,
                               radius_m=0, min_free_levels=2)
    x0, y0 = plan.origin_xy_cell
    assert plan.state[0 - y0, 0 - x0] == 1
    assert plan.state[0 - y0, 1 - x0] == 0


def test_spread_positions_remain_in_one_component() -> None:
    """Предложенные центры принадлежат крупнейшей связной области."""
    import networkx as nx

    graph = nx.path_graph([(0, 0), (0, 1), (0, 2), (0, 3)])
    graph.add_edge((3, 0), (3, 1))
    assert spread_reachable_positions(graph, 2) == [(0, 0), (0, 3)]
