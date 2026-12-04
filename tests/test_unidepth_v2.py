"""Проверки границ входа CPU-адаптера UniDepth без загрузки весов."""

import numpy as np
import pytest

from uirs.models.unidepth_v2 import load_cpu_model, predict


def test_predict_requires_rgb_uint8() -> None:
    """Неверная размерность или шкала RGB не проходит в сеть молча."""
    with pytest.raises(ValueError):
        predict(None, np.ones((8, 8), dtype=np.uint8))
    with pytest.raises(ValueError):
        predict(None, np.ones((8, 8, 3), dtype=np.float32))


def test_load_requires_local_weight(tmp_path) -> None:
    """Отсутствующий вес не инициирует скрытую загрузку из сети."""
    with pytest.raises(FileNotFoundError):
        load_cpu_model(tmp_path)
