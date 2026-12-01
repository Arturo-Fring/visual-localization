"""Замкнутый граф должен давать согласованные ориентации."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from uirs.methods.rotation_graph import average_rotations


def test_rotation_averaging_recovers_noisy_three_view_loop() -> None:
    truth = [Rotation.from_euler("z", angle).as_matrix() for angle in (0, .1, .2)]
    edges = [(0, 1, truth[1].T @ truth[0]),
             (1, 2, truth[2].T @ truth[1]),
             (0, 2, Rotation.from_euler("z", .02).as_matrix() @ truth[2].T @ truth[0])]
    result = average_rotations(3, edges)
    error = Rotation.from_matrix(truth[2].T @ result[2]).magnitude()
    assert error < .02


def test_rotation_averaging_rejects_disconnected_graph() -> None:
    with pytest.raises(ValueError, match="connected"):
        average_rotations(3, [(0, 1, np.eye(3))])
