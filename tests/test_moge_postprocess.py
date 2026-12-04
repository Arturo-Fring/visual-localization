"""Синтетические проверки геометрии и единиц измерения MoGe-2."""

import numpy as np
from uirs.geometry.moge_postprocess import postprocess


def test_recovers_metric_plane_and_intrinsics() -> None:
    """Восстановить известные f, сдвиг Z и метрический масштаб плоскости."""
    height, width = 48, 64
    focal, shift, scale = 1.4, .8, 2.0
    yy, xx = np.mgrid[:height, :width]
    uv = np.stack(((2 * xx + 1 - width) / np.hypot(width, height),
                   (2 * yy + 1 - height) / np.hypot(width, height)), axis=-1)
    z = 2.5 + .01 * xx
    points = np.concatenate((uv * ((z + shift) / focal)[..., None], z[..., None]), axis=-1)
    # Сырые Z ниже истинных на shift: аналитические лучи используют z+shift.
    result = postprocess(points, np.ones((height, width)), scale)
    assert abs(result.focal_diagonal - focal) < 1e-3
    assert abs(result.shift - shift) < 1e-3
    np.testing.assert_allclose(result.depth_m, (z + shift) * scale, atol=1e-3)
    assert result.K[0, 0] > 0
