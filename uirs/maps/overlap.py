"""Двунаправленное перекрытие метрических RGB-D наблюдений."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .rgbd_surfaces import RgbdView, point_cloud, visible_surface_cells


@dataclass(frozen=True)
class BidirectionalOverlap:
    """Доли видимых ячеек A→B и B→A, их гармоническое среднее."""

    a_visible_in_b: float
    b_visible_in_a: float
    harmonic_mean: float
    cells_a: int
    cells_b: int
    shared_a_in_b: int
    shared_b_in_a: int


def bidirectional_overlap(a: RgbdView, b: RgbdView, *,
                          pixel_stride: int = 4, voxel_m: float = .1,
                          depth_tolerance_m: float = .15) -> BidirectionalOverlap:
    """Сопоставить две поверхности по проектируемой и измеренной Z-глубине.

    Из каждого вида создаётся облако в мировой системе с известной
    T_world_optical. Точки A проектируются в B; ячейка считается общей,
    если |Z_projected-Z_B| <= допуска в метрах. Затем направление
    меняется. Доли имеют разные знаменатели |A| и |B|, поэтому
    асимметрия отражает различное поле зрения/плотность наблюдения.
    Истинные позы здесь oracle для анализа съёмки, не вход RGB-only VPR.
    """
    if pixel_stride < 1 or voxel_m <= 0 or depth_tolerance_m < 0:
        raise ValueError("Недопустимый шаг, размер ячейки или допуск")
    cloud_a = point_cloud(a, stride=pixel_stride)
    cloud_b = point_cloud(b, stride=pixel_stride)
    cells_a = {tuple(row) for row in np.floor(np.asarray(cloud_a.points) / voxel_m).astype(int)}
    cells_b = {tuple(row) for row in np.floor(np.asarray(cloud_b.points) / voxel_m).astype(int)}
    a_in_b = visible_surface_cells(cloud_a, b, voxel_m, depth_tolerance_m)
    b_in_a = visible_surface_cells(cloud_b, a, voxel_m, depth_tolerance_m)
    fraction_ab = len(a_in_b) / len(cells_a) if cells_a else 0.
    fraction_ba = len(b_in_a) / len(cells_b) if cells_b else 0.
    harmonic = (2 * fraction_ab * fraction_ba / (fraction_ab + fraction_ba)
                if fraction_ab + fraction_ba else 0.)
    return BidirectionalOverlap(fraction_ab, fraction_ba, harmonic,
                                len(cells_a), len(cells_b), len(a_in_b), len(b_in_a))
