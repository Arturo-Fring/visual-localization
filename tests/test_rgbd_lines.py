"""Проверить единицы и координаты RGB-D подъёма линий."""

import numpy as np
import pytest

from uirs.geometry.rgbd_lines import backproject, sample_depth


def test_backprojection_uses_optical_z_depth() -> None:
    """Два пикселя при Z=2 м сохраняют горизонтальный базис 1 м."""
    K = np.array([[100., 0., 50.], [0., 100., 40.], [0., 0., 1.]])
    np.testing.assert_allclose(backproject(np.array([50., 40.]), 2., K), [0., 0., 2.])
    np.testing.assert_allclose(backproject(np.array([100., 40.]), 2., K), [1., 0., 2.])
    with pytest.raises(ValueError):
        backproject(np.array([50., 40.]), float("nan"), K)


def test_depth_sample_ignores_invalid_values() -> None:
    """Медиана локальной глубины не должна использовать NaN или Inf."""
    depth = np.array([[np.nan, 2., np.inf], [2., 2., 3.], [0., 2., 2.]])
    assert sample_depth(depth, np.array([1., 1.])) == 2.
    assert sample_depth(depth, np.array([20., 20.])) is None
