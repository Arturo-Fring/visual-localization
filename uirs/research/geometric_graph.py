"""Граф наблюдений по трекам восстановленных трёхмерных ориентиров.

Два кадра видят общий ориентир, если SfM связал их наблюдения с одной
3D-точкой. Это не доказывает проходимость между позициями камер или
глобальное визуальное сходство изображений.
"""

from __future__ import annotations

from collections.abc import Mapping, Iterable


def covisibility_edges(
    tracks_by_image: Mapping[str, Iterable[int]], min_shared: int = 2,
) -> list[dict[str, int | str]]:
    """Подсчитать |P_i ∩ P_j| после устранения повторов ID точек в кадре."""
    if type(min_shared) is not int or min_shared <= 0:
        raise ValueError("min_shared must be a positive integer")
    tracks = {name: set(points) for name, points in tracks_by_image.items()}
    names = sorted(tracks)
    return [
        {"source": first, "target": second, "shared_points": count}
        for i, first in enumerate(names)
        for second in names[i + 1:]
        if (count := len(tracks[first] & tracks[second])) >= min_shared
    ]
