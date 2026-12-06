"""Проверить масштабирование калибровки для сравнения карт глубины."""

import numpy as np

from examples.library.compare_saved_geometry_graphs import resize_view
from uirs.maps.rgbd_surfaces import RgbdView


def test_resize_preserves_pixel_center_ray() -> None:
    """Центр старого пикселя после resize задаёт тот же оптический луч."""
    K = np.array([[200., 0., 200.5], [0., 200., 150.5], [0., 0., 1.]])
    view = RgbdView("a", np.zeros((300, 400, 3), np.uint8),
                    np.ones((300, 400), np.float32), K, np.eye(4))
    resized = resize_view(view, 168, 224)
    assert resized.depth_m.shape == (168, 224)
    np.testing.assert_allclose(resized.K[0, 0], 112.)
    np.testing.assert_allclose(resized.K[0, 2], (200.5 + .5) * 224 / 400 - .5)
    np.testing.assert_allclose(resized.K[1, 2], (150.5 + .5) * 168 / 300 - .5)
