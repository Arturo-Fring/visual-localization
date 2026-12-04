"""Разреженная трёхмерная occupancy-карта из лучей RGB-D датчика."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from uirs.maps.rgbd_surfaces import RgbdView


Cell = tuple[int, int, int]


@dataclass
class OccupancyGrid:
    """Занятые и свободные клетки; отсутствие в обоих множествах — unknown."""

    voxel_m: float
    occupied: set[Cell]
    free: set[Cell]

    def save(self, path: Path) -> None:
        """Сохранить размер клетки в метрах и индексы клеток в сжатом NPZ."""
        np.savez_compressed(path, voxel_m=np.array(self.voxel_m),
                            occupied=np.array(sorted(self.occupied), dtype=np.int32).reshape(-1, 3),
                            free=np.array(sorted(self.free), dtype=np.int32).reshape(-1, 3))

    @classmethod
    def load(cls, path: Path) -> "OccupancyGrid":
        """Загрузить сохранённую карту с явным состоянием unknown."""
        with np.load(path, allow_pickle=False) as data:
            return cls(float(data["voxel_m"]),
                       {tuple(row) for row in data["occupied"]},
                       {tuple(row) for row in data["free"]})


def build_occupancy(views: list[RgbdView], voxel_m: float = 0.2,
                    stride: int = 8, max_depth_m: float = 8.0) -> OccupancyGrid:
    """Слить дискретные свободные лучи и конечные попадания в 3D-сетку.

    Для пикселя с оптической Z=d строится луч с направлением
    K⁻¹[u,v,1], масштабированный по Z. Промежуточные клетки объявляются
    свободными, конечная — занятой. Пропущенная глубина ничего не доказывает;
    занятость побеждает противоречивый free-голос. Это бинарная карта
    наблюдений, не вероятностный OctoMap и не карта проходимости.
    """
    if voxel_m <= 0 or stride < 1 or max_depth_m <= 0:
        raise ValueError("Invalid occupancy resolution")
    occupied: set[Cell] = set()
    free: set[Cell] = set()
    for view in views:
        height, width = view.depth_m.shape
        yy, xx = np.mgrid[0:height:stride, 0:width:stride]
        depths = view.depth_m[::stride, ::stride].ravel()
        pixels = np.column_stack((xx.ravel(), yy.ravel(), np.ones(xx.size)))
        good = np.isfinite(depths) & (depths > voxel_m) & (depths < max_depth_m)
        directions = pixels[good] @ np.linalg.inv(view.K).T
        camera_points = directions * depths[good, None]
        rotation = view.T_world_optical[:3, :3]
        origin = view.T_world_optical[:3, 3]
        for endpoint in camera_points @ rotation.T + origin:
            ray = endpoint - origin
            distance = np.linalg.norm(ray)
            occupied.add(tuple(np.floor(endpoint / voxel_m).astype(int)))
            steps = max(1, int((distance - voxel_m) / (voxel_m / 2)))
            for point in origin + np.linspace(0, 1 - voxel_m / distance, steps)[:, None] * ray:
                free.add(tuple(np.floor(point / voxel_m).astype(int)))
    free.difference_update(occupied)
    return OccupancyGrid(voxel_m, occupied, free)
