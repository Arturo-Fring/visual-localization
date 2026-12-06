"""Проверить асимметрию покрытия поверхности двух RGB-D видов."""

import numpy as np

from uirs.maps.overlap import bidirectional_overlap
from uirs.maps.rgbd_surfaces import RgbdView


def make_view(name: str, depth: np.ndarray) -> RgbdView:
    """Создать фронтальную камеру с шагом лучей около 4 см на Z=1 м."""
    height, width = depth.shape
    K = np.array([[25., 0., width / 2], [0., 25., height / 2], [0., 0., 1.]])
    return RgbdView(name, np.zeros((height, width, 3), np.uint8), depth, K, np.eye(4))


def test_identical_views_have_full_overlap() -> None:
    """Одинаковые наблюдения дают единицу в обоих направлениях."""
    a = make_view("a", np.ones((20, 30), np.float32))
    result = bidirectional_overlap(a, a, pixel_stride=1)
    assert result.a_visible_in_b == result.b_visible_in_a == result.harmonic_mean == 1.


def test_missing_depth_makes_overlap_asymmetric() -> None:
    """Узкий вид B почти целиком виден в A, обратное покрытие меньше."""
    full = np.ones((20, 30), np.float32)
    partial = full.copy()
    partial[:, 15:] = np.nan
    result = bidirectional_overlap(make_view("a", full), make_view("b", partial),
                                   pixel_stride=1)
    assert 0.3 < result.a_visible_in_b < 0.7
    assert result.b_visible_in_a > .95
    assert result.harmonic_mean < result.b_visible_in_a
