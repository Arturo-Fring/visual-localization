"""Группировка RGB-D наблюдений в ограниченные локальные подкарты."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from .rgbd_surfaces import RgbdView


@dataclass(frozen=True)
class LocalSubmap:
    """Именованная группа видов с центром в мировой системе, в метрах."""

    name: str
    center_world_m: np.ndarray
    views: tuple[RgbdView, ...]


def group_by_distance(views: list[RgbdView], radius_m: float,
                      max_views: int) -> list[LocalSubmap]:
    """Последовательно сгруппировать камеры по расстоянию до центра группы.

    Входные T_world_optical метрические. Каждая подкарта содержит не более
    `max_views` кадров в радиусе `radius_m` от первого центра; порядок входа
    определяет результат. Это организация данных, не оценка поз или слияние
    TSDF. Перекрывающиеся подкарты можно создавать отдельной стратегией.
    """
    if radius_m <= 0 or max_views < 1:
        raise ValueError("Positive radius and view budget required")
    pending = list(views)
    groups: list[LocalSubmap] = []
    while pending:
        anchor = pending.pop(0)
        center = anchor.T_world_optical[:3, 3].copy()
        chosen = [anchor]
        remaining = []
        for view in pending:
            distance = np.linalg.norm(view.T_world_optical[:3, 3] - center)
            if distance <= radius_m and len(chosen) < max_views:
                chosen.append(view)
            else:
                remaining.append(view)
        groups.append(LocalSubmap(f"submap_{len(groups):03d}", center, tuple(chosen)))
        pending = remaining
    return groups
