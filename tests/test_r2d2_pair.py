"""Проверить контракт сопоставления и эпиполярной проверки R2D2."""

import numpy as np

from examples.library.r2d2_pair_cpu import fundamental_inliers, ratio_matches


def test_ratio_matches_rejects_ambiguous_descriptor() -> None:
    """Одинаковые два кандидата не должны проходить тест Лоу."""
    first = np.array([[1., 0.], [0., 1.]], dtype=np.float32)
    second = np.array([[1., 0.], [1., 0.], [0., 1.]], dtype=np.float32)
    pairs = ratio_matches(first, second)
    assert pairs.tolist() == [[1, 2]]


def test_fundamental_requires_eight_correspondences() -> None:
    """Недостаточное число пар не задаёт фундаментальную матрицу."""
    xy = np.zeros((7, 2), dtype=np.float32)
    matches = np.column_stack([np.arange(7), np.arange(7)])
    assert not fundamental_inliers(xy, xy, matches).any()
