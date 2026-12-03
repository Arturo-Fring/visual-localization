"""Пилотное формирование мест кластеризацией наблюдений reference-карты."""

from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform


def cluster_observations(descriptors: np.ndarray, places: int, *,
                         positions_xy: np.ndarray | None = None,
                         spatial_weight: float = 0.0) -> np.ndarray:
    """Разбить N наблюдений на K мест по визуально-пространственной близости.

    Косинусная дистанция нормированных D-мерных дескрипторов смешивается
    с евклидовой дистанцией XY (метры), нормированной на максимум набора:
    d=(1-w)d_visual/max(d_visual)+w d_spatial/max(d_spatial).
    Average linkage не учитывает проходимость и непрерывность маршрута;
    кластеры — только кандидаты мест, не физический граф переходов.
    При w>0 позиции берутся лишь из reference-карты, не из query.
    """
    values = np.asarray(descriptors, dtype=float)
    if (values.ndim != 2 or not 1 <= places <= len(values)
            or not 0 <= spatial_weight <= 1 or not np.isfinite(values).all()
            or np.any(np.linalg.norm(values, axis=1) < 1e-12)):
        raise ValueError("Invalid clustering input")
    unit = values / np.linalg.norm(values, axis=1, keepdims=True)
    visual = np.maximum(0, 1 - np.clip(unit @ unit.T, -1, 1))
    visual /= max(float(visual.max()), 1e-12)
    if spatial_weight:
        xy = np.asarray(positions_xy, dtype=float)
        if xy.shape != (len(values), 2) or not np.isfinite(xy).all():
            raise ValueError("Spatial clustering requires N×2 positions")
        spatial = np.linalg.norm(xy[:, None] - xy[None], axis=2)
        spatial /= max(float(spatial.max()), 1e-12)
        distance = (1 - spatial_weight) * visual + spatial_weight * spatial
    else:
        distance = visual
    np.fill_diagonal(distance, 0)
    if len(values) == 1:
        return np.ones(1, dtype=int)
    tree = linkage(squareform(distance, checks=True), method="average")
    return fcluster(tree, t=places, criterion="maxclust")
