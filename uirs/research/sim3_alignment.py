"""Выравнивание центров камер Sim(3) методом наименьших квадратов для оценки.

Минимизируем Σ || y_i - (s R x_i + t) ||² при s>0, R∈SO(3), t∈R³.
Это меняет калибровку общей системы координат, но не относительную геометрию.
После выравнивания отдельно проверяем ориентации полных поз.
"""

from __future__ import annotations

import numpy as np


def align_centers(source: np.ndarray, target: np.ndarray) -> dict:
    """Вернуть масштаб, собственное вращение, перенос и выровненные центры N×3."""
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    if (source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3
            or len(source) < 3 or not np.isfinite(source).all()
            or not np.isfinite(target).all()):
        raise ValueError("Need >=3 finite corresponding 3D centers")
    mean_source, mean_target = source.mean(axis=0), target.mean(axis=0)
    centered_source = source - mean_source
    centered_target = target - mean_target
    variance = float(np.sum(centered_source ** 2))
    if variance <= 1e-12 or np.linalg.matrix_rank(centered_source) < 2:
        raise ValueError("Source centers have insufficient spatial spread")
    u, singular, vt = np.linalg.svd(centered_source.T @ centered_target)
    signs = np.diag([1., 1., np.linalg.det(vt.T @ u.T)])
    rotation = vt.T @ signs @ u.T
    scale = float(np.sum(singular * np.diag(signs)) / variance)
    if scale <= 0:
        raise ValueError("No positive similarity scale")
    translation = mean_target - scale * rotation @ mean_source
    aligned = scale * (source @ rotation.T) + translation
    return {"scale": scale, "rotation": rotation,
            "translation": translation, "aligned": aligned}
