"""Контракты автоматического разбиения карты и графа наблюдений."""

import numpy as np

from uirs.maps.free_space import FreeSpacePlan
from uirs.maps.place_partition import (boundary_graph, clearance_partition,
                                       normalized_cut, assign_positions_to_regions)


def test_clearance_partition_separates_rooms_across_narrow_passage() -> None:
    """Два широких ядра остаются разными при узкой физической связи."""
    mask = np.zeros((15, 25), dtype=bool)
    mask[2:13, 1:10] = True
    mask[2:13, 15:24] = True
    mask[7, 9:16] = True
    plan = FreeSpacePlan(.25, (0, 0), mask.astype(np.uint8), mask)
    result = clearance_partition(plan, core_clearance_m=.75, min_core_cells=2)
    assert result.labels[7, 4] != result.labels[7, 20]
    assert np.all(result.labels[mask] > 0)
    graph = boundary_graph(result.labels, .25)
    assert graph.number_of_nodes() == 2
    assert graph.number_of_edges() == 1
    assert graph.edges[1, 2]["verification"] == "candidate_shared_grid_boundary"


def test_normalized_cut_separates_two_dense_groups() -> None:
    """Слабая связь двух групп даёт конечный нормированный разрез."""
    weight = np.full((6, 6), .01)
    weight[:3, :3] = 1
    weight[3:, 3:] = 1
    labels, cuts = normalized_cut(weight, threshold=.1)
    assert len(set(labels[:3])) == len(set(labels[3:])) == 1
    assert labels[0] != labels[3]
    assert len(cuts) == 1
    assert 0 < cuts[0] < .1


def test_unknown_cells_never_become_places() -> None:
    """Необследованные клетки остаются без метки топологического узла."""
    mask = np.zeros((7, 7), dtype=bool)
    mask[2:5, 2:5] = True
    plan = FreeSpacePlan(.25, (0, 0), mask.astype(np.uint8), mask)
    result = clearance_partition(plan)
    assert result.labels[0, 0] == 0
    assert result.labels[3, 3] > 0


def test_distant_camera_position_remains_unassigned() -> None:
    """Кадр вдали от известной свободной области не получает выдуманный узел."""
    mask = np.zeros((5, 5), dtype=bool)
    mask[2, 2] = True
    plan = FreeSpacePlan(.25, (0, 0), mask.astype(np.uint8), mask)
    labels = mask.astype(np.int32)
    assignments, distances = assign_positions_to_regions(
        plan, labels, np.array([[.625, .625], [2., 2.]]), max_distance_m=.5)
    assert assignments.tolist() == [1, 0]
    assert distances[0] == 0
    assert distances[1] > .5
