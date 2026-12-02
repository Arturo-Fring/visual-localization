"""CPU-оценка безмасштабной относительной позы по калиброванным RGB-точкам."""

from __future__ import annotations

import cv2
import numpy as np


def estimate_cv_pose(
    points0: np.ndarray, points1: np.ndarray, k: np.ndarray,
    width: int, height: int, *, threshold_px: float = 1.5,
) -> dict:
    """Оценить T_second_first через существенную матрицу и RANSAC OpenCV.

    Входы — пары N×2 в пикселях кадров width×height и общая K 3×3 в тех
    же пикселях. E=[t]×R даёт только направление t; длина нормирована
    к единице, `translation_scale="unknown"`. Порог задан в пикселях.
    GT, глубина и метрическая база не используются.
    """
    p0, p1 = np.asarray(points0, float), np.asarray(points1, float)
    k = np.asarray(k, float)
    if (p0.ndim != 2 or p0.shape[1:] != (2,) or p0.shape != p1.shape
            or k.shape != (3, 3) or min(width, height) <= 0 or threshold_px <= 0
            or not np.isfinite(p0).all() or not np.isfinite(p1).all()
            or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0):
        raise ValueError("Invalid calibrated correspondences")
    if len(p0) < 8:
        return {"status": "insufficient_matches", "inliers": 0}
    essential, mask = cv2.findEssentialMat(p0, p1, k, cv2.RANSAC,
                                           0.999, threshold_px, maxIters=10000)
    if essential is None:
        return {"status": "estimation_failed", "inliers": 0}
    # OpenCV иногда возвращает несколько блоков E; пока используется первый.
    inliers, rotation, translation, _ = cv2.recoverPose(
        essential[:3], p0, p1, k, mask=mask)
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation.ravel()
    return {"status": "estimated", "inliers": int(inliers),
            "T_second_first": transform.tolist(), "translation_scale": "unknown"}
