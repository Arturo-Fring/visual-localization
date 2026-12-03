"""Малая Bundle Adjustment для исследования поз и пространственных точек."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from uirs.geometry.triangulation import View, project


@dataclass(frozen=True)
class BundleResult:
    """Оптимизированные камеры, точки и RMS ошибки в пикселях."""

    views: list[View]
    points_world: np.ndarray
    initial_rms_px: float
    final_rms_px: float
    success: bool
    evaluations: int


def optimize_bundle(
    views: list[View], points_world: np.ndarray,
    observations: list[tuple[int, int, np.ndarray]], *,
    optimize_poses: bool = True,
    translation_scale: Literal["metric", "unknown"] = "unknown",
    max_evaluations: int = 100,
) -> BundleResult:
    """Минимизировать сумму квадратов пиксельных ошибок проекции.

    Наблюдение (i,j,xy) связывает камеру i, точку j и пиксель xy (2,).
    Неизвестные: X_j∈R³ и для свободных камер ось-угол r_i∈R³,
    t_i∈R³ матрицы T_camera_world. Первая камера фиксируется для устранения
    SE(3)-калибровки. Вторая камера фиксируется для устранения масштаба:
    даже при метрических входах свободные точки и позы иначе сохраняют
    подобие Sim(3). При метрических входах длина фиксированной базы — метры;
    их метричность вызывающий обязан доказать.
    Для больших задач используйте разреженный специализированный решатель.
    """
    if translation_scale not in ("metric", "unknown") or len(views) < 2:
        raise ValueError("Invalid scale or fewer than two views")
    points = np.asarray(points_world, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite N×3 points")
    if not observations:
        raise ValueError("At least one observation is required")
    view_ids = np.array([i for i, _, _ in observations], dtype=int)
    point_ids = np.array([j for _, j, _ in observations], dtype=int)
    xy = np.asarray([p for _, _, p in observations], dtype=float)
    if (xy.shape != (len(observations), 2) or not np.isfinite(xy).all()
            or min(view_ids) < 0 or max(view_ids) >= len(views)
            or min(point_ids) < 0 or max(point_ids) >= len(points)):
        raise ValueError("Invalid bundle observation")
    fixed = 2
    moving = list(range(fixed, len(views))) if optimize_poses else []
    camera_parameters = np.concatenate([
        np.r_[Rotation.from_matrix(views[i].T_camera_world[:3, :3]).as_rotvec(),
              views[i].T_camera_world[:3, 3]] for i in moving
    ]) if moving else np.empty(0)
    initial = np.r_[points.ravel(), camera_parameters]

    def unpack(parameters: np.ndarray) -> tuple[np.ndarray, list[View]]:
        """Разобрать вектор переменных в N×3 точки и калиброванные камеры."""
        new_points = parameters[:points.size].reshape(points.shape)
        new_views = list(views)
        for offset, index in enumerate(moving):
            rotation = Rotation.from_rotvec(parameters[points.size + 6*offset:points.size + 6*offset + 3]).as_matrix()
            translation = parameters[points.size + 6*offset + 3:points.size + 6*offset + 6]
            matrix = np.eye(4)
            matrix[:3, :3], matrix[:3, 3] = rotation, translation
            new_views[index] = View(views[index].K, matrix)
        return new_points, new_views

    def residual(parameters: np.ndarray) -> np.ndarray:
        """Сложить (û-u,v̂-v) для всех наблюдений в пикселях."""
        new_points, new_views = unpack(parameters)
        output = np.empty_like(xy)
        for index, view in enumerate(new_views):
            positions = np.flatnonzero(view_ids == index)
            if len(positions):
                predicted, valid = project(new_points[point_ids[positions]], view)
                output[positions] = np.where(valid[:, None], predicted - xy[positions], 1e4)
        return output.ravel()

    initial_rms = float(np.sqrt(np.mean(residual(initial)**2)))
    fitted = least_squares(residual, initial, method="trf", loss="linear",
                           max_nfev=max_evaluations)
    optimized_points, optimized_views = unpack(fitted.x)
    final_rms = float(np.sqrt(np.mean(residual(fitted.x)**2)))
    return BundleResult(optimized_views, optimized_points, initial_rms,
                        final_rms, bool(fitted.success), fitted.nfev)
