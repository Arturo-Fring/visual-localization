"""Отбор RGB-D кадров по графу перекрытия вокселизированных поверхностей."""

from __future__ import annotations

from collections.abc import Mapping

import networkx as nx
import numpy as np

from uirs.maps.rgbd_surfaces import RgbdView, point_cloud


def visible_voxels(view: RgbdView, *, voxel_m: float = 0.3,
                   pixel_stride: int = 4) -> set[tuple[int, int, int]]:
    """Квантовать наблюдаемые точки в мировой системе координат.

    Для мировой точки p∈R³ индекс ячейки равен floor(p/voxel_m).
    `T_world_optical` должен задавать метрическую позу; предсказанные
    позы с неизвестным масштабом нельзя смешивать с этим графом.
    Редкая пиксельная сетка ограничивает RAM, но меняет IoU относительно
    полного авторского RGB-D алгоритма.
    """
    if voxel_m <= 0 or pixel_stride < 1:
        raise ValueError("Нужны положительный воксель и шаг пикселей")
    cloud = point_cloud(view, stride=pixel_stride)
    coordinates = np.floor(np.asarray(cloud.points) / voxel_m).astype(np.int32)
    return {tuple(int(value) for value in row) for row in coordinates}


def voxel_overlap_graph(voxels: Mapping[str, set[tuple[int, int, int]]],
                        *, threshold: float = 0.3) -> nx.Graph:
    """Связать кадры при IoU(A,B)>порог и сохранить непрерывный вес ребра.

    IoU=|A∩B|/|A∪B| для множеств **наблюдаемых** мировых ячеек. Пустые
    множества дают нуль. Граф описывает геометрическое перекрытие кадров,
    но не физический проход и не визуальное сходство.
    """
    if not 0 <= threshold <= 1:
        raise ValueError("Порог IoU должен лежать в [0,1]")
    graph = nx.Graph()
    graph.add_nodes_from(sorted(voxels))
    names = sorted(voxels)
    for index, first in enumerate(names):
        for second in names[index + 1:]:
            intersection = len(voxels[first] & voxels[second])
            union = len(voxels[first] | voxels[second])
            score = intersection / union if union else 0.0
            if score > threshold:
                graph.add_edge(first, second, iou=score, shared_voxels=intersection)
    return graph


def pairwise_voxel_iou(voxels: Mapping[str, set[tuple[int, int, int]]]) -> tuple[list[str], np.ndarray]:
    """Вернуть симметричную матрицу IoU и порядок строк по ID кадров.

    Диагональ равна 1 для непустого наблюдения и 0 для пустого. Матрица
    позволяет сравнивать пороги без повторного извлечения RGB-D точек.
    """
    names = sorted(voxels)
    scores = np.zeros((len(names), len(names)), dtype=np.float64)
    for i, first in enumerate(names):
        for j in range(i, len(names)):
            second = names[j]
            union = len(voxels[first] | voxels[second])
            intersection = len(voxels[first] & voxels[second])
            scores[i, j] = scores[j, i] = intersection / union if union else 0.0
    return names, scores


def dominating_views(graph: nx.Graph) -> list[str]:
    """Выбрать доминирующее множество по алгоритму NetworkX.

    Для каждого v∈V выполняется v∈S либо ∃u∈S:(u,v)∈E. Это
    эвристическое доминирующее множество, не доказанный глобальный
    минимум |S|. Изолированные вершины обязательно остаются в S.
    Результат детерминирован при сортируемых строковых ID.
    """
    if graph.is_directed() or any(not isinstance(node, str) for node in graph):
        raise ValueError("Ожидается неориентированный граф строковых ID")
    names = sorted(graph)
    indices = {name: index for index, name in enumerate(names)}
    ordered = nx.Graph()
    ordered.add_nodes_from(range(len(names)))
    ordered.add_edges_from(sorted((min(indices[a], indices[b]),
                                   max(indices[a], indices[b])) for a, b in graph.edges))
    return [names[index] for index in sorted(nx.dominating_set(ordered))]
