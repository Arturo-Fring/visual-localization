"""Математические контракты графа RGB-D перекрытия и доминирования."""

from __future__ import annotations

import networkx as nx
import numpy as np

from uirs.research.dominating_views import (
    dominating_views, pairwise_voxel_iou, voxel_overlap_graph,
)


def test_iou_graph_and_dominating_set() -> None:
    """Общая ячейка даёт IoU 1/3; изолированный кадр обязан сохраниться."""
    voxels = {"a": {(0, 0, 0), (1, 0, 0)},
              "b": {(1, 0, 0), (2, 0, 0)},
              "c": {(9, 0, 0)}}
    names, scores = pairwise_voxel_iou(voxels)
    assert names == ["a", "b", "c"]
    assert scores[0, 1] == 1 / 3
    assert np.allclose(scores, scores.T)
    graph = voxel_overlap_graph(voxels, threshold=0.3)
    assert graph.number_of_edges() == 1
    assert graph["a"]["b"]["iou"] == 1 / 3
    selected = dominating_views(graph)
    assert "c" in selected
    assert len(selected) == 2
    assert nx.is_dominating_set(graph, selected)


def test_threshold_and_empty_sets() -> None:
    """Строгий знак > не создаёт связи при равенстве порогу или пустой геометрии."""
    voxels = {"a": {(0, 0, 0)}, "b": {(0, 0, 0)}, "empty": set()}
    assert voxel_overlap_graph(voxels, threshold=1).number_of_edges() == 0
    names, scores = pairwise_voxel_iou(voxels)
    assert scores[names.index("empty"), names.index("empty")] == 0


def test_dominating_set_independent_of_edge_insertion_order() -> None:
    """Авторская NetworkX-эвристика не должна зависеть от hash-порядка ID."""
    edges = [("a", "b"), ("b", "c"), ("c", "d"), ("d", "e")]
    first = nx.Graph(edges)
    second = nx.Graph(reversed(edges))
    assert dominating_views(first) == dominating_views(second)


def test_surface_coverage_uses_reference_union() -> None:
    """Покрытие поверхности не следует путать с доминированием вершин."""
    from scripts.lab_compare_dominating_views import surface_coverage

    voxels = {"a": {(0, 0, 0), (1, 0, 0)},
              "b": {(1, 0, 0), (2, 0, 0)}}
    assert surface_coverage(voxels, ["a"]) == 2 / 3
    assert surface_coverage(voxels, ["a", "b"]) == 1
