"""Экспериментальные разбиения геометрической карты и графа наблюдений."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import networkx as nx
from scipy.linalg import eigh
from scipy.ndimage import distance_transform_edt, label
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from uirs.maps.free_space import FreeSpacePlan


@dataclass(frozen=True)
class ClearancePartition:
    """Метки областей H×W; ноль означает неизвестную или недопустимую клетку."""

    labels: np.ndarray
    clearance_m: np.ndarray
    core_labels: np.ndarray


def clearance_partition(plan: FreeSpacePlan, *, core_clearance_m: float = 0.75,
                        min_core_cells: int = 10) -> ClearancePartition:
    """Выделить широкие ядра и приписать узкие проходы ближайшему по пути ядру.

    Вход — допустимость центра базы H×W и размер клетки в метрах. Расстояние
    до unknown/препятствия вычисляется евклидовым distance transform. Связные
    ядра с просветом ≥core_clearance_m становятся затравками без заданного
    числа мест. Остальные клетки получают метку ближайшего ядра по длине
    4-связного пути внутри компоненты. Компонента без ядра образует отдельную
    область. Граница двух меток — гипотеза перехода, а не физическая проверка.
    Малые изолированные ядра отбрасываются как шум; параметры имеют физический
    смысл, но пока не оптимизированы по локализации.
    """
    if core_clearance_m <= 0 or min_core_cells < 1:
        raise ValueError("Просвет и минимальная площадь ядра должны быть положительными")
    mask = np.asarray(plan.admissible, dtype=bool)
    clearance = distance_transform_edt(mask) * plan.resolution_m
    raw, count = label(mask & (clearance >= core_clearance_m),
                       structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
    core = np.zeros(mask.shape, dtype=np.int32)
    next_id = 1
    for index in range(1, count + 1):
        cells = raw == index
        if int(cells.sum()) >= min_core_cells:
            core[cells] = next_id
            next_id += 1
    assigned = core.copy()
    queue = deque(map(tuple, np.argwhere(core > 0)))
    while queue:
        row, col = queue.popleft()
        for rr, cc in ((row - 1, col), (row + 1, col),
                       (row, col - 1), (row, col + 1)):
            if (0 <= rr < mask.shape[0] and 0 <= cc < mask.shape[1]
                    and mask[rr, cc] and assigned[rr, cc] == 0):
                assigned[rr, cc] = assigned[row, col]
                queue.append((rr, cc))
    remaining, number = label(mask & (assigned == 0),
                              structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
    for index in range(1, number + 1):
        assigned[remaining == index] = next_id
        next_id += 1
    return ClearancePartition(assigned, clearance, core)


def normalized_cut(weight: np.ndarray, *, threshold: float = 0.35,
                   min_group_size: int = 2) -> tuple[np.ndarray, list[float]]:
    """Рекурсивно разбить граф наблюдений по взвешенному Normalized Cut.

    W — симметричная неотрицательная матрица N×N; W_ii обнуляется.
    Для A и B: Ncut=cut(A,B)/assoc(A,V)+cut(A,B)/assoc(B,V).
    Вектор второй собственной моды нормированного лапласиана задаёт порядок,
    после чего проверяются все допустимые пороги и точное значение Ncut.
    Разрез принимается при Ncut<threshold и достаточном размере обеих частей.
    Это воспроизводит принцип рекурсивной spectral bisection, но не авторскую
    вероятностную функцию весов датчиков и не полный SLAM.
    """
    matrix = np.asarray(weight, dtype=float)
    if (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]
            or not np.isfinite(matrix).all() or (matrix < 0).any()
            or not np.allclose(matrix, matrix.T) or not 0 < threshold < 2
            or min_group_size < 1):
        raise ValueError("Некорректная матрица весов или параметры разбиения")
    matrix = matrix.copy()
    np.fill_diagonal(matrix, 0)
    if len(matrix) == 0:
        return np.zeros(0, dtype=np.int32), []
    groups: list[np.ndarray] = []
    accepted_cuts: list[float] = []

    def split(indices: np.ndarray) -> None:
        """Рекурсивно разделить текущий набор индексов, если разрез допустим."""
        local = matrix[np.ix_(indices, indices)]
        components, component_labels = connected_components(local > 0, directed=False)
        if components > 1:
            for component in range(components):
                split(indices[component_labels == component])
            return
        if len(indices) < 2 * min_group_size:
            groups.append(indices)
            return
        degree = local.sum(axis=1)
        inv_sqrt = 1 / np.sqrt(degree)
        laplacian = np.eye(len(indices)) - inv_sqrt[:, None] * local * inv_sqrt[None, :]
        _, vectors = eigh(laplacian, subset_by_index=[0, 1])
        order = np.argsort(vectors[:, 1] * inv_sqrt, kind="stable")
        best: tuple[float, int] | None = None
        for size in range(min_group_size, len(indices) - min_group_size + 1):
            left, right = order[:size], order[size:]
            cut = local[np.ix_(left, right)].sum()
            score = cut / degree[left].sum() + cut / degree[right].sum()
            if best is None or score < best[0]:
                best = (float(score), size)
        assert best is not None
        if best[0] >= threshold:
            groups.append(indices)
            return
        accepted_cuts.append(best[0])
        split(indices[order[:best[1]]])
        split(indices[order[best[1]:]])

    split(np.arange(len(matrix)))
    labels = np.zeros(len(matrix), dtype=np.int32)
    for group_id, indices in enumerate(sorted(groups, key=lambda group: int(group.min())), 1):
        labels[indices] = group_id
    return labels, accepted_cuts


def boundary_graph(labels: np.ndarray, resolution_m: float) -> nx.Graph:
    """Получить лишь кандидатные переходы между смежными областями XY.

    Каждый контакт 4-соседних клеток добавляет отрезок границы длиной
    resolution_m. Вес ребра — длина общей границы в метрах; это не длина
    маршрута и не свидетельство проходимости реальным роботом.
    """
    if labels.ndim != 2 or resolution_m <= 0 or np.any(labels < 0):
        raise ValueError("Нужны неотрицательные метки H×W и размер клетки")
    graph = nx.Graph()
    graph.add_nodes_from(int(value) for value in np.unique(labels) if value > 0)
    for row in range(labels.shape[0]):
        for col in range(labels.shape[1]):
            a = int(labels[row, col])
            if a == 0:
                continue
            for rr, cc in ((row + 1, col), (row, col + 1)):
                if rr >= labels.shape[0] or cc >= labels.shape[1]:
                    continue
                b = int(labels[rr, cc])
                if b <= 0 or a == b:
                    continue
                if not graph.has_edge(a, b):
                    graph.add_edge(a, b, boundary_m=0.0,
                                   verification="candidate_shared_grid_boundary")
                graph[a][b]["boundary_m"] += resolution_m
    return graph


def assign_positions_to_regions(plan: FreeSpacePlan, labels: np.ndarray,
                                xy_m: np.ndarray, *, max_distance_m: float = .5
                                ) -> tuple[np.ndarray, np.ndarray]:
    """Связать XY-позиции наблюдений с близкими допустимыми областями.

    Вход: XY формы N×2 в метрах системы мира; labels — H×W.
    Выход: ID областей (0 при отсутствии надёжной привязки) и евклидово
    расстояние до ближайшего центра допустимой клетки в метрах.
    Близость не доказывает физический путь через стену; это только
    диагностика полноты карты перед совместным отбором наблюдений.
    """
    points = np.asarray(xy_m, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 2
            or not np.isfinite(points).all() or labels.shape != plan.state.shape
            or max_distance_m < 0):
        raise ValueError("Некорректные позиции, метки или порог расстояния")
    cells = np.argwhere(labels > 0)
    if len(cells) == 0:
        return np.zeros(len(points), dtype=np.int32), np.full(len(points), np.inf)
    centers = np.asarray([plan.world_xy(int(row), int(col)) for row, col in cells])
    distances, indices = cKDTree(centers).query(points)
    assigned = labels[cells[indices, 0], cells[indices, 1]].astype(np.int32)
    assigned[distances > max_distance_m] = 0
    return assigned, distances
