"""Восстановление камеры и метрической глубины из сырых выходов MoGe-2."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class MogeGeometry:
    """Точки H×W×3 и Z-глубина H×W в метрах; K в пикселях."""

    points_m: np.ndarray
    depth_m: np.ndarray
    K: np.ndarray
    valid: np.ndarray
    focal_diagonal: float
    shift: float


def recover_focal_shift(points: np.ndarray, mask: np.ndarray,
                        known_focal: float | None = None) -> tuple[float, float]:
    """Оценить f и Δz из f·(x,y)/(z+Δz)≈(u,v).

    f измеряется относительно половины диагонали изображения. Для скорости
    используются ближайшие отсчёты сетки 64×64, как в PyTorch-версии автора.
    Главная точка предполагается в центре; дисторсия отсутствует.
    """
    height, width = points.shape[:2]
    if points.shape != (height, width, 3) or mask.shape != (height, width):
        raise ValueError("Invalid pointmap or mask shape")
    # F.interpolate(..., mode="nearest") берёт floor(i·input/output).
    xs = np.minimum(np.arange(64) * width // 64, width - 1).astype(int)
    ys = np.minimum(np.arange(64) * height // 64, height - 1).astype(int)
    xx, yy = np.meshgrid(xs, ys)
    uv = np.stack(((2 * xx + 1 - width) / np.hypot(width, height),
                   (2 * yy + 1 - height) / np.hypot(width, height)), axis=-1)
    sampled = points[yy, xx]
    valid = mask[yy, xx] & np.isfinite(sampled).all(axis=-1)
    if valid.sum() < 2:
        raise ValueError("Too few valid points to recover camera")
    xy, z, target = sampled[valid, :2], sampled[valid, 2], uv[valid]

    def residual(shift_array: np.ndarray) -> np.ndarray:
        """Вычислить двумерные остатки при текущем сдвиге Z."""
        ray = xy / (z[:, None] + shift_array[0])
        focal = known_focal if known_focal is not None else np.sum(ray * target) / np.sum(ray * ray)
        return (focal * ray - target).ravel()

    shift = float(least_squares(residual, x0=np.array([0.]), method="lm", ftol=1e-3).x[0])
    ray = xy / (z[:, None] + shift)
    focal = float(known_focal if known_focal is not None else np.sum(ray * target) / np.sum(ray * ray))
    if not np.isfinite(focal) or focal <= 0 or not np.isfinite(shift):
        raise ValueError("Camera recovery is degenerate")
    return focal, shift


def postprocess(points: np.ndarray, mask: np.ndarray, metric_scale: float,
                known_focal: float | None = None) -> MogeGeometry:
    """Повторить `infer()`: Z-сдвиг, pinhole-перепроекцию и масштаб.

    Входные точки H×W×3 аффинны; `metric_scale` взят из raw forward.
    Результат в оптической системе камеры, X вправо, Y вниз, Z вперёд.
    Невалидная глубина равна inf. Известная f задаётся в единицах половины
    диагонали, а не в пикселях.
    """
    height, width = points.shape[:2]
    if not np.isfinite(metric_scale) or metric_scale <= 0:
        raise ValueError("Invalid metric scale")
    valid = np.asarray(mask) > .5
    focal, shift = recover_focal_shift(points, valid, known_focal)
    fx = fy = focal * np.hypot(width, height) / 2
    cx, cy = width / 2, height / 2
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)
    depth = (points[..., 2] + shift) * metric_scale
    valid = valid & np.isfinite(depth) & (depth > 0)
    yy, xx = np.mgrid[:height, :width]
    xyz = np.stack(((xx + .5 - cx) * depth / fx,
                    (yy + .5 - cy) * depth / fy, depth), axis=-1)
    return MogeGeometry(np.where(valid[..., None], xyz, np.inf),
                        np.where(valid, depth, np.inf), K, valid, focal, shift)
