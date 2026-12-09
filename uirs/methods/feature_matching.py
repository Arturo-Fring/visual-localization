"""Методы сопоставления двух изображений, отдельно от извлечения признаков."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np


def match_float_descriptors(
    points0: np.ndarray, descriptors0: np.ndarray,
    points1: np.ndarray, descriptors1: np.ndarray, *, ratio: float = 0.8,
) -> tuple[np.ndarray, np.ndarray]:
    """Сопоставить L2-дескрипторы по ratio и взаимной ближайшей точке.

    Точки имеют размер N×2 в пикселях своих кадров, дескрипторы N×D.
    Выходные массивы M×2 сохраняют порядок первого кадра.
    """
    import cv2

    if not 0 < ratio < 1:
        raise ValueError("Ratio must lie between zero and one")
    p0, p1 = np.asarray(points0), np.asarray(points1)
    d0, d1 = np.asarray(descriptors0, np.float32), np.asarray(descriptors1, np.float32)
    if (p0.ndim != 2 or p1.ndim != 2 or p0.shape[1:] != (2,) or p1.shape[1:] != (2,)
            or d0.ndim != 2 or d1.ndim != 2 or d0.shape[0] != len(p0)
            or d1.shape[0] != len(p1) or d0.shape[1] != d1.shape[1]):
        raise ValueError("Expected aligned Nx2 points and NxD descriptors")
    if len(d0) == 0 or len(d1) < 2:
        empty = np.empty((0, 2), dtype=float)
        return empty, empty.copy()
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    reverse = {match.queryIdx: match.trainIdx for match in matcher.match(d1, d0)}
    accepted = []
    for pair in matcher.knnMatch(d0, d1, k=2):
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            if reverse.get(pair[0].trainIdx) == pair[0].queryIdx:
                accepted.append(pair[0])
    return p0[[match.queryIdx for match in accepted]].reshape(-1, 2), p1[[match.trainIdx for match in accepted]].reshape(-1, 2)


def sift_ratio_mutual(first: tuple, second: tuple, *, ratio: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    """Вернуть две матрицы N×2 пиксельных соответствий после ratio и взаимной проверки."""
    import cv2

    if not 0 < ratio < 1:
        raise ValueError("Ratio must lie between zero and one")
    keys0, desc0 = first
    keys1, desc1 = second
    empty = np.empty((0, 2), dtype=float)
    if desc0 is None or desc1 is None or len(desc0) == 0 or len(desc1) < 2:
        return empty, empty.copy()
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    reverse = {match.queryIdx: match.trainIdx for match in matcher.match(desc1, desc0)}
    accepted = []
    for neighbors in matcher.knnMatch(desc0, desc1, k=2):
        if len(neighbors) == 2:
            best, second_best = neighbors
            if best.distance < ratio * second_best.distance and reverse.get(best.trainIdx) == best.queryIdx:
                accepted.append(best)
    return (np.asarray([keys0[m.queryIdx].pt for m in accepted], dtype=float).reshape(-1, 2),
            np.asarray([keys1[m.trainIdx].pt for m in accepted], dtype=float).reshape(-1, 2))


def fundamental_inlier_count(points0: np.ndarray, points1: np.ndarray,
                             threshold_px: float = 1.5) -> dict:
    """Оценить F по пикселям N×2 и число RANSAC-инлайеров.

    Уравнение x₂ᵀ F x₁=0 не задаёт метрической позы и масштаба. При N<8
    или вырожденной конфигурации возвращается ноль; большой счёт сам по
    себе не доказывает правильное топологическое место.
    """
    import cv2

    first, second = np.asarray(points0), np.asarray(points1)
    if (first.ndim != 2 or second.ndim != 2 or first.shape != second.shape
            or first.shape[1] != 2 or not np.isfinite(first).all()
            or not np.isfinite(second).all() or threshold_px <= 0):
        raise ValueError("Ожидаются конечные соответствия N×2 и положительный порог")
    if len(first) < 8:
        return {"matches": len(first), "inliers": 0, "status": "insufficient_matches"}
    _, mask = cv2.findFundamentalMat(first, second, cv2.FM_RANSAC,
                                     threshold_px, .99)
    if mask is None:
        return {"matches": len(first), "inliers": 0, "status": "failed"}
    return {"matches": len(first), "inliers": int(mask.sum()), "status": "estimated"}


class SuperPointLightGlueMatcher:
    """Сопоставить два набора SuperPoint через закреплённый код LightGlue."""

    def __init__(self, source: Path):
        if not (source / "lightglue").is_dir():
            raise ValueError("LightGlue source is missing")
        sys.path.insert(0, str(source))
        from lightglue import LightGlue
        self.model = LightGlue(features="superpoint", flash=False).eval()

    def match(self, first: dict, second: dict) -> tuple[np.ndarray, np.ndarray]:
        """Вернуть соответствующие точки N×2 в пикселях масштабированных кадров."""
        result = self.model({"image0": first, "image1": second})
        pairs = result["matches"][0].cpu().numpy()
        first_xy = first["keypoints"][0].cpu().numpy()
        second_xy = second["keypoints"][0].cpu().numpy()
        return first_xy[pairs[:, 0]], second_xy[pairs[:, 1]]
