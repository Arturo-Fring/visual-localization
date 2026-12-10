"""Проверка направления преобразования и переноса маски PnP на исходные пары."""

import numpy as np


def test_reference_depth_query_intrinsics_and_outlier():
    from uirs.workflows.replay_geometry import verify_pair

    rng = np.random.default_rng(42)
    pixels = rng.integers([10, 10], [90, 90], (30, 2))
    z = rng.uniform(2, 4, len(pixels))
    depth = np.full((100, 100), np.nan)
    depth[pixels[:, 1], pixels[:, 0]] = z
    k = np.array([[80., 0, 50], [0, 80., 50], [0, 0, 1]])
    kq = np.array([[120., 0, 61], [0, 125., 55], [0, 0, 1]])
    xyz = np.column_stack(((pixels - 50) * z[:, None] / 80, z))
    q3 = xyz + [0.2, 0., 0.1]
    homogeneous = q3 @ kq.T
    q = homogeneous[:, :2] / homogeneous[:, 2:]
    q[-1] += 60
    depth[tuple(pixels[0][::-1])] = np.nan
    result = verify_pair(pixels, q, depth, k, kq)
    assert result["status"] == "estimated"
    assert result["inliers"] >= 26
    assert not result["matches"][0]["inlier"]
    assert not result["matches"][-1]["inlier"]
    np.testing.assert_allclose(np.array(result["T_query_reference"])[:3, 3], [0.2, 0, 0.1], atol=1e-4)
