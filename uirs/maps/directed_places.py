"""Простые прототипы места с сохранением направления наблюдения."""

from __future__ import annotations

from collections import defaultdict
from math import floor, pi

import numpy as np


def directional_prototypes(vectors: np.ndarray, places: list[str],
                           yaws_rad: list[float], bins: int = 4) -> tuple[np.ndarray, list[str], list[int]]:
    """Усреднить L2-дескрипторы по (место, сектор азимута).

    Вход N×D и N углов в радианах; сектор имеет ширину 2π/bins.
    Выход M×D нормируется по L2. Секторы задаются мировой ориентацией
    камеры из reference-разметки; при оценке query-азимут не используется,
    выбирается максимум сходства по всем секторам места.
    """
    array = np.asarray(vectors, dtype=float)
    if (array.ndim != 2 or not len(array) or len(array) != len(places)
            or len(array) != len(yaws_rad)
            or bins < 1 or not np.isfinite(array).all()
            or not np.isfinite(yaws_rad).all()
            or not np.allclose(np.linalg.norm(array, axis=1), 1, atol=1e-3)
            or "transition" in places):
        raise ValueError("Несогласованные reference дескрипторы, места или yaw")
    groups: dict[tuple[str, int], list[np.ndarray]] = defaultdict(list)
    for vector, place, yaw in zip(array, places, yaws_rad):
        sector = int(floor(((yaw + pi) % (2 * pi)) / (2 * pi) * bins))
        groups[(place, sector)].append(vector)
    keys = sorted(groups)
    means = np.stack([np.mean(groups[key], axis=0) for key in keys])
    norms = np.linalg.norm(means, axis=1)
    if np.any(norms < 1e-12):
        raise ValueError("Противоположные дескрипторы уничтожили прототип")
    return means / norms[:, None], [place for place, _ in keys], [sector for _, sector in keys]


def directed_transition_groups(views: list[dict]) -> dict[str, list[str]]:
    """Группировать переходные кадры по ориентированному физическому ребру.

    Ключ `A->B` отличается от `B->A`; прочие кадры исключаются. Это
    индекс наблюдений, а не новый проходимый узел топологической карты.
    """
    groups: dict[str, list[str]] = defaultdict(list)
    for view in views:
        if view["planned_place"] == "transition":
            first, second = view["route_edge"]
            groups[f"{first}->{second}"].append(view["id"])
    return dict(groups)
