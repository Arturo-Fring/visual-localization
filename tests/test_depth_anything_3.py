"""Контракты локального адаптера Depth Anything 3."""

import numpy as np
import pytest

from uirs.models.depth_anything_3 import DepthAnything3Small


def test_missing_source(tmp_path):
    """Отсутствующий авторский код обнаруживается до импорта модели."""
    with pytest.raises(FileNotFoundError):
        DepthAnything3Small(tmp_path, tmp_path)


def test_image_contract():
    """Пустой набор и неверный формат кадра отклоняются до inference."""
    model = object.__new__(DepthAnything3Small)
    with pytest.raises(ValueError):
        model.predict([])
    with pytest.raises(ValueError):
        model.predict([np.zeros((4, 4), dtype=np.uint8)])
