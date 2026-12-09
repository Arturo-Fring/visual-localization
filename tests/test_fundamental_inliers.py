"""Проверки геометрической верификации пиксельных соответствий."""

import numpy as np
import pytest

from uirs.methods.feature_matching import fundamental_inlier_count


def test_too_few_matches_cannot_estimate_fundamental() -> None:
    """Семь пар не определяют используемую здесь восьмиточечную оценку."""
    points = np.zeros((7, 2), dtype=float)
    assert fundamental_inlier_count(points, points)["status"] == "insufficient_matches"


def test_mismatched_point_arrays_rejected() -> None:
    """Разные числа точек не должны попадать в OpenCV решатель."""
    with pytest.raises(ValueError):
        fundamental_inlier_count(np.zeros((8, 2)), np.zeros((7, 2)))
