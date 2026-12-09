"""Консервативная 2D-карта кандидатов на проезд из RGB-D occupancy-вокселей."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
from scipy.ndimage import binary_erosion

from uirs.maps.occupancy import OccupancyGrid


@dataclass(frozen=True)
class FreeSpacePlan:
    """Состояния клеток мира XY и кандидаты на центр робота.

    `state` имеет форму H×W: 0=unknown, 1=наблюдённый свободный,
    2=занятый. `admissible` уже учитывает радиус круглой базы.
    `origin_xy_cell` — индексы мировой сетки, не метры. Путь между
    центрами ещё не является физически проверенным переходом youBot.
    """

    resolution_m: float
    origin_xy_cell: tuple[int, int]
    state: np.ndarray
    admissible: np.ndarray

    def world_xy(self, row: int, column: int) -> tuple[float, float]:
        """Вернуть метрический центр клетки в системе мира Gazebo."""
        x0, y0 = self.origin_xy_cell
        return (float((x0 + column + 0.5) * self.resolution_m),
                float((y0 + row + 0.5) * self.resolution_m))


def plan_from_occupancy(grid: OccupancyGrid, *, z_min_m: float = 0.2,
                        z_max_m: float = 1.4, radius_m: float = 0.3,
                        min_free_levels: int = 1) -> FreeSpacePlan:
    """Проецировать наблюдённые воксели и учесть круглую базу робота.

    Занятость любого вокселя между z_min и z_max запрещает XY-клетку.
    Свободной она считается при ≥min_free_levels разных наблюдённых
    высотах и отсутствии занятости. Для радиуса r центр допустим,
    только если все клетки на расстоянии ≤r вокруг него свободны:
    это бинарная эрозия. Unknown всегда блокирует допуск. Лучи камеры
    могут проходить над низким препятствием, поэтому это лишь кандидат
    на проезд; коллизии и динамика youBot требуют Gazebo-проверки.
    """
    if (grid.voxel_m <= 0 or not 0 <= z_min_m < z_max_m or radius_m < 0
            or min_free_levels < 1):
        raise ValueError("Некорректные высоты, разрешение или радиус")
    def inside(z: int) -> bool:
        """Проверить высоту центра вокселя в метрах мира."""
        return z_min_m <= (z + 0.5) * grid.voxel_m <= z_max_m
    occupied_xy = {(x, y) for x, y, z in grid.occupied if inside(z)}
    free_levels: dict[tuple[int, int], set[int]] = {}
    for x, y, z in grid.free:
        if inside(z):
            free_levels.setdefault((x, y), set()).add(z)
    observed_free = {xy for xy, levels in free_levels.items()
                     if len(levels) >= min_free_levels} - occupied_xy
    known = occupied_xy | observed_free
    if not known:
        raise ValueError("Нет наблюдённых клеток в выбранном диапазоне высот")
    min_x = min(x for x, _ in known) - 1
    max_x = max(x for x, _ in known) + 1
    min_y = min(y for _, y in known) - 1
    max_y = max(y for _, y in known) + 1
    state = np.zeros((max_y - min_y + 1, max_x - min_x + 1), dtype=np.uint8)
    for x, y in observed_free:
        state[y - min_y, x - min_x] = 1
    for x, y in occupied_xy:
        state[y - min_y, x - min_x] = 2
    reach = int(np.ceil(radius_m / grid.voxel_m))
    offsets = np.arange(-reach, reach + 1)
    yy, xx = np.meshgrid(offsets, offsets, indexing="ij")
    footprint = (xx * grid.voxel_m) ** 2 + (yy * grid.voxel_m) ** 2 <= radius_m ** 2 + 1e-12
    admissible = binary_erosion(state == 1, structure=footprint, border_value=0)
    return FreeSpacePlan(grid.voxel_m, (int(min_x), int(min_y)), state, admissible)


def candidate_reachability_graph(plan: FreeSpacePlan) -> nx.Graph:
    """Соединить соседние допустимые центры четырьмя метрическими рёбрами.

    Узел — пара (row,column), ребро — локальный кандидат перехода длиной
    `resolution_m`. Граф не подтверждает, что робот действительно проедет:
    для физического графа нужны симуляционные маршруты и коллизии.
    """
    graph = nx.Graph()
    height, width = plan.admissible.shape
    for row in range(height):
        for column in range(width):
            if not plan.admissible[row, column]:
                continue
            node = (row, column)
            graph.add_node(node, xy_m=plan.world_xy(row, column))
            for other in ((row - 1, column), (row, column - 1)):
                r, c = other
                if r >= 0 and c >= 0 and plan.admissible[r, c]:
                    graph.add_edge(node, other, length_m=plan.resolution_m,
                                   verification="candidate_from_rgbd")
    return graph


def spread_reachable_positions(graph: nx.Graph, count: int) -> list[tuple[int, int]]:
    """Выбрать удалённые друг от друга центры одной связной компоненты.

    Сначала берётся лексически первый узел крупнейшей компоненты,
    затем максимизируется кратчайшее графовое расстояние до уже выбранных.
    Это геометрический контроль для съёмки, не Next Best View и не
    гарантия физической достижимости. Метрика расстояния равна числу
    шагов сетки; метрическая длина получается умножением на размер клетки.
    """
    if count < 0:
        raise ValueError("Число позиций должно быть неотрицательным")
    if count == 0 or graph.number_of_nodes() == 0:
        return []
    component = min(nx.connected_components(graph), key=lambda group: (-len(group), min(group)))
    eligible = sorted(component)
    selected = [eligible[0]]
    while len(selected) < min(count, len(eligible)):
        distances = [nx.single_source_shortest_path_length(graph, node) for node in selected]
        remaining = (node for node in eligible if node not in selected)
        best = min(remaining, key=lambda node: (-min(d[node] for d in distances), node))
        selected.append(best)
    return selected
