"""Математические контракты оценки виртуальной глубины."""

import numpy as np
import pytest

from uirs.maps.render_evaluation import compare_depth


def test_depth_partition():
    """Совпадение, ложный передний слой, задний слой и дыра разделены."""
    predicted = np.array([[1.0, 0.7], [1.3, np.nan]])
    measured = np.ones((2, 2))
    result = compare_depth(predicted, measured, tolerance_m=0.1)
    assert result["coverage_of_measured"] == 0.75
    assert result["agree_fraction"] == 0.25
    assert result["false_front_fraction"] == 0.25
    assert result["behind_fraction"] == 0.25
    assert result["hole_fraction"] == 0.25


def test_shape_contract():
    """Несовпадающие разрешения нельзя сравнивать по пикселям."""
    with pytest.raises(ValueError):
        compare_depth(np.ones((2, 2)), np.ones((3, 3)))
