"""Аналитические проверки геометрии, которую реально использует Open3D."""

import numpy as np
import pytest

from uirs.maps.rgbd_surfaces import RgbdView, point_cloud


@pytest.mark.parametrize("kind", ["nan_K", "skew", "scale", "reflection", "nan_pose"])
def test_unsupported_geometry_is_rejected(kind):
    """Неподдерживаемая калибровка не должна превращаться в неверное облако."""
    k, t = np.eye(3), np.eye(4)
    if kind == "nan_K":
        k[0, 0] = np.nan
    elif kind == "skew":
        k[0, 1] = .2
    elif kind == "scale":
        t[0, 0] = 2
    elif kind == "reflection":
        t[0, 0] = -1
    else:
        t[0, 3] = np.nan
    with pytest.raises(ValueError):
        RgbdView("bad", np.zeros((2, 2, 3), np.uint8), np.ones((2, 2)), k, t)


def test_optical_z_backprojection_and_world_translation():
    """Пиксель (1,1) при Z=2 даёт (2,2,2), не единичный наклонный луч."""
    t = np.eye(4)
    t[:3, 3] = [3, 4, 5]
    view = RgbdView("plane", np.zeros((2, 2, 3), np.uint8),
                    np.full((2, 2), 2.), np.eye(3), t)
    points = np.asarray(point_cloud(view).points)
    assert np.allclose(points, [[3, 4, 7], [5, 4, 7], [3, 6, 7], [5, 6, 7]])
