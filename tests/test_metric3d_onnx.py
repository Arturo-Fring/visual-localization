"""Проверки входного контракта CPU-адаптера Metric3D ONNX."""

import numpy as np
import pytest

from uirs.models.metric3d_onnx import Metric3DOnnx


def test_missing_weight(tmp_path):
    """Отсутствующий локальный checkpoint должен давать явную ошибку."""
    with pytest.raises(FileNotFoundError):
        Metric3DOnnx(tmp_path / "missing.onnx")


def test_rgb_contract():
    """Неподходящий тип кадра отклоняется до вызова ONNX Runtime."""
    model = object.__new__(Metric3DOnnx)
    with pytest.raises(ValueError):
        model.predict(np.zeros((4, 4), dtype=np.uint8))
