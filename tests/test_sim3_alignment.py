"""Sim(3)-выравнивание нужно лишь для оценки, но не для реконструкции."""

import numpy as np

from uirs.research.sim3_alignment import align_centers


def test_align_centers_recovers_positive_scale_rotation_and_translation() -> None:
    source = np.array([[0., 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3], [1, 2, 3]])
    rotation = np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])
    target = 2.5 * (source @ rotation.T) + [4, -2, 1]
    result = align_centers(source, target)
    assert abs(result["scale"] - 2.5) < 1e-10
    assert np.allclose(result["rotation"], rotation)
    assert np.allclose(result["translation"], [4, -2, 1])
