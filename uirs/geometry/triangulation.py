"""Проекция, триангуляция и диагностика геометрии перспективных камер."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class View:
    """Калиброванная камера: K (3×3), T_camera_world (4×4).

    Перенос имеет единицу мировой системы: метры лишь при метрических
    входных позах. Координаты изображения и K измеряются в одних пикселях.
    """

    K: np.ndarray
    T_camera_world: np.ndarray

    def __post_init__(self) -> None:
        """Проверить размерности и невырожденность калибровки и позы."""
        k = np.asarray(self.K, dtype=float)
        t = np.asarray(self.T_camera_world, dtype=float)
        if (k.shape != (3, 3) or t.shape != (4, 4)
                or not np.isfinite(k).all() or not np.isfinite(t).all()
                or abs(np.linalg.det(k)) < 1e-12
                or not np.allclose(t[3], [0, 0, 0, 1])
                or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(t[:3, :3]), 1, atol=1e-5)):
            raise ValueError("Invalid calibrated rigid camera")
        object.__setattr__(self, "K", k)
        object.__setattr__(self, "T_camera_world", t)

    @property
    def center_world(self) -> np.ndarray:
        """Центр камеры C=-Rᵀt в единицах мировой системы."""
        r, t = self.T_camera_world[:3, :3], self.T_camera_world[:3, 3]
        return -r.T @ t


def project(points_world: np.ndarray, view: View) -> tuple[np.ndarray, np.ndarray]:
    """Проецировать N×3 точки; вернуть N×2 пиксели и маску z_camera>0.

    Используется p~K(RX+t). Точки позади камеры получают NaN; дисторсия
    не моделируется, поэтому входные пиксели должны быть недисторсированными.
    """
    points = np.asarray(points_world, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Expected N×3 world points")
    camera = points @ view.T_camera_world[:3, :3].T + view.T_camera_world[:3, 3]
    valid = camera[:, 2] > 1e-9
    homogeneous = camera @ view.K.T
    pixels = np.full((len(points), 2), np.nan)
    pixels[valid] = homogeneous[valid, :2] / homogeneous[valid, 2, None]
    return pixels, valid


def reprojection_errors(point_world: np.ndarray, observations: list[tuple[View, np.ndarray]]) -> np.ndarray:
    """Вернуть евклидовы ошибки в пикселях для одной 3D-точки и M наблюдений."""
    return np.array([np.linalg.norm(project(np.asarray(point_world)[None], view)[0][0] - xy)
                     for view, xy in observations])


def ray_angle_degrees(first: View, first_xy: np.ndarray, second: View, second_xy: np.ndarray) -> float:
    """Угол между мировыми лучами двух пикселей в градусах, от 0 до 180."""
    def direction(view: View, xy: np.ndarray) -> np.ndarray:
        """Перевести однородный пиксель через K⁻¹ и Rᵀ в мировой луч."""
        ray = view.T_camera_world[:3, :3].T @ np.linalg.solve(view.K, [*xy, 1.0])
        return ray / np.linalg.norm(ray)
    a, b = direction(first, first_xy), direction(second, second_xy)
    return float(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))


@dataclass(frozen=True)
class Triangulation:
    """Результат DLT: мировая точка, пиксельные ошибки и углы лучей."""

    point_world: np.ndarray
    errors_px: np.ndarray
    minimum_angle_deg: float
    positive_depth: bool


def triangulate(observations: list[tuple[View, np.ndarray]]) -> Triangulation:
    """Оценить 3D-точку по M≥2 видам линейным однородным DLT.

    Для каждого нормированного пикселя (u,v) добавляются строки
    u P₃-P₁ и v P₃-P₂, где P=[R|t]. Решение — правый сингулярный
    вектор матрицы 2M×4. Нулевая база и точка на бесконечности запрещены.
    Углы и ошибки служат диагностикой, а не гарантией точности 3D.
    """
    if len(observations) < 2:
        raise ValueError("Triangulation needs at least two observations")
    rows = []
    for view, xy in observations:
        normalized = np.linalg.solve(view.K, [*np.asarray(xy, dtype=float), 1.0])
        p = view.T_camera_world[:3]
        rows.extend((normalized[0] * p[2] - p[0], normalized[1] * p[2] - p[1]))
    _, values, vectors = np.linalg.svd(np.asarray(rows), full_matrices=False)
    # Единственная точка требует ранга ≥3. При чистом вращении или нулевой
    # базе SVD может вернуть конечный центр камеры вместо точки сцены.
    if values[0] == 0 or values[-2] <= values[0] * 1e-10:
        raise ValueError("Degenerate triangulation without independent rays")
    singular = vectors[-1]
    if abs(singular[3]) < 1e-10:
        raise ValueError("Degenerate triangulation at infinity")
    point = singular[:3] / singular[3]
    depths = [float((view.T_camera_world[:3, :3] @ point + view.T_camera_world[:3, 3])[2])
              for view, _ in observations]
    angles = [ray_angle_degrees(a, xy_a, b, xy_b)
              for i, (a, xy_a) in enumerate(observations)
              for b, xy_b in observations[i + 1:]]
    return Triangulation(point, reprojection_errors(point, observations),
                         min(angles), all(depth > 0 for depth in depths))


def triangulate_two(first: View, first_xy: np.ndarray, second: View, second_xy: np.ndarray) -> Triangulation:
    """Частный двухвидовой случай `triangulate` с теми же единицами."""
    return triangulate([(first, first_xy), (second, second_xy)])
