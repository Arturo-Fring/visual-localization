"""У калиброванной RGB-оценки позы неизвестен масштаб переноса."""

import numpy as np

from uirs.methods.poselib_pose import estimate_relative_pose


def test_poselib_recovers_direction_without_claiming_metric_scale() -> None:
    rng = np.random.default_rng(42)
    world = rng.uniform([-2, -1, 3], [2, 1, 7], size=(100, 3))
    k = np.array([[400., 0, 200], [0, 400, 150], [0, 0, 1]])
    first = world[:, :2] / world[:, 2, None] * 400 + [200, 150]
    shifted = world - [0.3, 0, 0]
    second = shifted[:, :2] / shifted[:, 2, None] * 400 + [200, 150]
    result = estimate_relative_pose(first, second, k, 400, 300)
    assert result["status"] == "estimated"
    assert result["inliers"] >= 90
    assert result["T_second_first"][0][3] < -0.9
    assert result["translation_scale"] == "unknown"
