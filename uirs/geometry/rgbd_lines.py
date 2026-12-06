"""Поднять обнаруженные 2D-отрезки в оптическую систему RGB-D камеры."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class LiftedLine:
    """Пара концов UV (2×2 px) и XYZ (2×3 м) в оптической системе камеры."""

    uv: np.ndarray
    xyz: np.ndarray


def backproject(uv: np.ndarray, depth_m: float, K: np.ndarray) -> np.ndarray:
    """Вычислить X=Z·K⁻¹[u,v,1] в метрах для оптической Z-глубины."""
    if not np.isfinite(depth_m) or depth_m <= 0:
        raise ValueError("Глубина должна быть положительной и конечной")
    pixel = np.array([uv[0], uv[1], 1.], dtype=float)
    return depth_m * np.linalg.solve(K, pixel)


def sample_depth(depth: np.ndarray, uv: np.ndarray, radius: int = 1) -> float | None:
    """Взять медиану валидных Z-глубин в окрестности радиуса `radius` px."""
    x, y = np.rint(uv).astype(int)
    if not (0 <= x < depth.shape[1] and 0 <= y < depth.shape[0]):
        return None
    patch = depth[max(y - radius, 0):y + radius + 1,
                  max(x - radius, 0):x + radius + 1]
    valid = patch[np.isfinite(patch) & (patch > 0)]
    return float(np.median(valid)) if len(valid) else None


def lift_lines(rgb: np.ndarray, depth_m: np.ndarray, K: np.ndarray,
               min_length_px: float = 20., max_relative_depth_range: float = .2,
               ) -> tuple[list[LiftedLine], dict[str, int]]:
    """Обнаружить LSD-отрезки и отбросить линии, пересекающие разрыв глубины.

    RGB имеет H×W×3 uint8, depth — H×W метров по оптической Z, K — 3×3.
    Для пяти точек вдоль отрезка берётся медиана 3×3. Отрезок принимается,
    если все пять значений существуют и (max Z - min Z)/median Z <= порога.
    Это эвристика поверхности, а не триангуляция нескольких видов.
    """
    if (rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8
            or depth_m.shape != rgb.shape[:2]
            or not np.issubdtype(depth_m.dtype, np.floating)
            or K.shape != (3, 3) or not np.isfinite(K).all()
            or abs(np.linalg.det(K)) < 1e-12
            or min_length_px <= 0 or not 0 <= max_relative_depth_range < 1):
        raise ValueError("Несогласованные RGB, depth, K или пороги")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    detected = cv2.createLineSegmentDetector().detect(gray)[0]
    segments = [] if detected is None else detected.reshape(-1, 4)
    accepted: list[LiftedLine] = []
    rejected_short = rejected_depth = 0
    for flat in segments:
        uv = flat.reshape(2, 2).astype(float)
        if np.linalg.norm(uv[1] - uv[0]) < min_length_px:
            rejected_short += 1
            continue
        depths = [sample_depth(depth_m, uv[0] * (1 - t) + uv[1] * t)
                  for t in np.linspace(0, 1, 5)]
        if (any(value is None for value in depths) or
                (max(depths) - min(depths)) / np.median(depths) > max_relative_depth_range):
            rejected_depth += 1
            continue
        xyz = np.stack([backproject(uv[0], depths[0], K),
                        backproject(uv[1], depths[-1], K)])
        accepted.append(LiftedLine(uv=uv, xyz=xyz))
    return accepted, {"detected": len(segments), "rejected_short": rejected_short,
                      "rejected_depth": rejected_depth, "accepted": len(accepted)}
