"""Ранние контракты SelaVPR без выделения GPU-памяти."""

import numpy as np
import pytest

from uirs.models.selavpr_local import load_model, describe


def test_missing_source(tmp_path):
    """Отсутствующий авторский код выявляется до CUDA-проверки."""
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path, tmp_path)


def test_invalid_rgb():
    """Неверная размерность RGB не достигает модели."""
    with pytest.raises(ValueError):
        describe(None, np.zeros((4, 4), dtype=np.uint8))
