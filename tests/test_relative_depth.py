"""Проверки ранговой оценки относительной глубины без метрических допущений."""

import numpy as np
import pytest

from scripts.lab_depth_anything_cpu import rank_correlation
from uirs.models.depth_anything import DepthAnythingV2Small


def test_rank_correlation_reverses_for_inverse_depth() -> None:
    metric = np.array([1., 2., 3., 4.])
    relative = np.array([4., 3., 2., 1.])
    assert rank_correlation(metric, relative) == pytest.approx(-1)
    assert rank_correlation(1 / metric, relative) == pytest.approx(1)


def test_rank_correlation_rejects_misaligned_arrays() -> None:
    with pytest.raises(ValueError):
        rank_correlation(np.ones(3), np.ones(2))


def test_depth_adapter_keeps_input_resolution() -> None:
    class FakeModel:
        def infer_image(self, image, input_size):
            assert image.shape == (10, 12, 3)
            assert input_size == 28
            return np.ones((10, 12), dtype=np.float32)

    adapter = DepthAnythingV2Small.__new__(DepthAnythingV2Small)
    adapter.model = FakeModel()
    assert adapter.predict(np.zeros((10, 12, 3), dtype=np.uint8), input_size=28).shape == (10, 12)
    with pytest.raises(ValueError):
        adapter.predict(np.zeros((10, 12, 3), dtype=np.float32))
