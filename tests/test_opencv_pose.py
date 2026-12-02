"""Математические контракты RGB-оценки относительной позы OpenCV."""

import cv2
import numpy as np
import pytest

from uirs.methods.opencv_pose import estimate_cv_pose


def test_synthetic_calibrated_pose_has_unknown_scale() -> None:
    rng = np.random.default_rng(42)
    points = rng.uniform([-2, -1.5, 3], [2, 1.5, 7], size=(100, 3))
    k = np.array([[400., 0, 320.], [0, 400., 240.], [0, 0, 1.]])
    rotation, _ = cv2.Rodrigues(np.array([0.01, 0.03, -0.02]))
    translation = np.array([0.4, 0.1, 0.05])
    camera0 = points
    camera1 = points @ rotation.T + translation
    uv0 = (camera0 @ k.T)[:, :2] / camera0[:, 2, None]
    uv1 = (camera1 @ k.T)[:, :2] / camera1[:, 2, None]
    result = estimate_cv_pose(uv0, uv1, k, 640, 480)
    assert result["status"] == "estimated"
    assert result["translation_scale"] == "unknown"
    assert result["inliers"] >= 90
    predicted = np.asarray(result["T_second_first"])
    assert np.linalg.norm(predicted[:3, 3]) == pytest.approx(1)
    assert np.dot(predicted[:3, 3], translation) / np.linalg.norm(translation) > 0.9


def test_cv_pose_rejects_mismatched_pixels() -> None:
    with pytest.raises(ValueError):
        estimate_cv_pose(np.zeros((8, 2)), np.zeros((7, 2)), np.eye(3), 640, 480)
