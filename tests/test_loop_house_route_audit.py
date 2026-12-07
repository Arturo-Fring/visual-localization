"""Геометрическая проверка ошибки маршрута."""

import numpy as np
import pytest

from examples.library.audit_loop_house_route_pilot import segment_error


def test_segment_error_clamps_to_endpoint() -> None:
    """За концом перехода расстояние считается до узла, а не до прямой."""
    start = np.array([0., 0.])
    end = np.array([2., 0.])
    assert segment_error(np.array([1., .1]), start, end) == pytest.approx(.1)
    assert segment_error(np.array([3., 0.]), start, end) == pytest.approx(1.)
