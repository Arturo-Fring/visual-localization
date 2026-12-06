"""Консервативная оценка информации неснятой позы по occupancy-фронтиру."""

from __future__ import annotations

import numpy as np

from uirs.maps.occupancy import OccupancyGrid


def first_unknown_cells(grid: OccupancyGrid, K: np.ndarray,
                        T_world_optical: np.ndarray, width: int, height: int,
                        pixel_stride: int = 20, max_range_m: float = 6.0) -> set[tuple[int, int, int]]:
    """Вернуть первые неизвестные воксели вдоль разреженных лучей камеры.

    Каждому уникальному первому unknown-вокселю приписывается 1 бит
    максимальной бинарной энтропии при p(occupied)=0,5. Луч останавливается
    на занятой клетке либо первом unknown. Это прокси ожидаемого выигрыша,
    не модель шума датчика, окклюзии за unknown или качества локализации.
    K задана в пикселях изображения width×height; координаты и дальность
    выражены в метрах мировой системы.
    """
    if (K.shape != (3, 3) or T_world_optical.shape != (4, 4)
            or width <= 0 or height <= 0 or pixel_stride < 1 or max_range_m <= 0):
        raise ValueError("Некорректная камера или параметры лучей")
    origin = T_world_optical[:3, 3]
    rotation = T_world_optical[:3, :3]
    inv_k = np.linalg.inv(K)
    unknown: set[tuple[int, int, int]] = set()
    for v in range(pixel_stride // 2, height, pixel_stride):
        for u in range(pixel_stride // 2, width, pixel_stride):
            direction = rotation @ (inv_k @ np.array([u, v, 1.0]))
            direction /= np.linalg.norm(direction)
            for distance in np.arange(grid.voxel_m, max_range_m, grid.voxel_m / 2):
                cell = tuple(np.floor((origin + direction * distance) / grid.voxel_m).astype(int))
                if cell in grid.occupied:
                    break
                if cell not in grid.free:
                    unknown.add(cell)
                    break
    return unknown
