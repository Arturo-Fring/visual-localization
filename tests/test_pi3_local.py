"""Проверки ранних контрактов Pi3/Pi3X без загрузки гигабайтных весов."""

import numpy as np
import pytest

from uirs.models.pi3_local import load_model, predict


def test_invalid_variant(tmp_path):
    """Неизвестный вариант отклоняется до обращения к CUDA."""
    with pytest.raises(ValueError):
        load_model(tmp_path, tmp_path, "unknown")


def test_invalid_images():
    """Неверные RGB-данные отклоняются до импорта PyTorch."""
    with pytest.raises(ValueError):
        predict(None, [np.zeros((4, 4), dtype=np.uint8)])
