"""Калиброванное движение RGB-пары через PoseLib, независимо от matcher.

T_second_first переводит 3D-координаты первой камеры во вторую. Масштаб
переноса из существенной матрицы произволен; интерпретируется лишь направление.
"""

from __future__ import annotations

import numpy as np


def estimate_relative_pose(
    points0: np.ndarray, points1: np.ndarray, k: np.ndarray,
    width: int, height: int, max_error_px: float = 2.0,
) -> dict:
    """Оценить относительную позу по N сопоставленным пиксельным точкам."""
    import poselib

    if (points0.shape != points1.shape or points0.ndim != 2 or points0.shape[1] != 2
            or k.shape != (3, 3) or len(points0) < 8
            or not np.isfinite(points0).all() or not np.isfinite(points1).all()
            or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0
            or width <= 0 or height <= 0 or max_error_px <= 0):
        raise ValueError("Expected >=8 finite N×2 matches and positive calibrated K")
    camera = {
        "model": "PINHOLE", "width": width, "height": height,
        "params": [float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])],
    }
    pose, info = poselib.estimate_relative_pose(
        np.asarray(points0, dtype=np.float64),
        np.asarray(points1, dtype=np.float64),
        camera, camera, {"max_error": max_error_px}, {},
    )
    if pose is None:
        return {"status": "estimation_failed", "input_matches": len(points0)}
    matrix = np.eye(4)
    matrix[:3, :] = pose.Rt
    return {
        "status": "estimated", "input_matches": len(points0),
        "inliers": int(info["num_inliers"]),
        "T_second_first": matrix.tolist(),
        "translation_scale": "unknown",
        "max_error_px": max_error_px,
    }
