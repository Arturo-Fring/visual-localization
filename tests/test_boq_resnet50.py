"""Проверки входного контракта BoQ ResNet50."""

import numpy as np
import pytest

from uirs.models.boq_resnet50 import BoQResNet50


def test_missing_source(tmp_path):
    """Отсутствующие исходники выявляются до загрузки весов."""
    with pytest.raises(FileNotFoundError):
        BoQResNet50(tmp_path, tmp_path / "model.pth")


def test_rgb_contract():
    """Неверная размерность изображения не допускает inference."""
    model = object.__new__(BoQResNet50)
    with pytest.raises(ValueError):
        model.describe(np.zeros((8, 8), dtype=np.uint8))
