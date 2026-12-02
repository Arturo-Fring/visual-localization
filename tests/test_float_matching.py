"""Проверки L2-сопоставления локальных дескрипторов разных моделей."""

import numpy as np
import pytest

from uirs.methods.feature_matching import match_float_descriptors


def test_mutual_ratio_matching_preserves_pixel_coordinates() -> None:
    points = np.array([[10., 20.], [30., 40.]])
    descriptors = np.array([[1., 0.], [0., 1.]], dtype=np.float32)
    second_points = np.array([[11., 21.], [31., 41.], [90., 90.]])
    second_descriptors = np.array([[0.99, 0.01], [0.01, 0.99], [0.5, 0.5]])
    first, second = match_float_descriptors(points, descriptors, second_points,
                                             second_descriptors)
    np.testing.assert_array_equal(first, points)
    np.testing.assert_array_equal(second, second_points[:2])


def test_float_matching_rejects_misaligned_descriptors() -> None:
    with pytest.raises(ValueError):
        match_float_descriptors(np.zeros((2, 2)), np.zeros((1, 3)),
                                np.zeros((2, 2)), np.zeros((2, 3)))
