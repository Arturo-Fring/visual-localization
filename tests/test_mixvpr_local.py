"""Проверки входного контракта и авторской нормировки MixVPR."""

import numpy as np
import pytest

from uirs.models.mixvpr_local import MixVPRLocal


def test_rgb_contract_without_loading_weights() -> None:
    """Отклонить глубину, неправильный тип и отсутствие RGB-канала."""
    model = object.__new__(MixVPRLocal)
    for image in (np.zeros((4, 5), np.uint8),
                  np.zeros((4, 5, 3), np.float32),
                  np.zeros((4, 5, 4), np.uint8)):
        with pytest.raises(ValueError, match="RGB uint8"):
            model.infer(image)
