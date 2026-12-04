"""Проверки raw-контракта MoGe без загрузки модели или выделения GPU."""

from types import SimpleNamespace
import numpy as np
import pytest

from uirs.models.moge2_onnx import infer_raw


class FakeSession:
    """Минимальная ONNX-сессия для проверки передачи входов."""

    def __init__(self, scale_name: str = "scale") -> None:
        """Выбрать имя четвёртого выхода из двух опубликованных контрактов."""
        self.scale_name = scale_name

    def get_inputs(self):
        """Вернуть ожидаемые имена входов официального графа."""
        return [SimpleNamespace(name=name) for name in ("image", "num_tokens")]

    def get_outputs(self):
        """Вернуть четыре ожидаемых промежуточных выхода."""
        return [SimpleNamespace(name=name) for name in
                ("points", "normal", "mask", self.scale_name)]

    def run(self, names, inputs):
        """Проверить бюджет токенов и вернуть маленькие конечные массивы."""
        assert inputs["image"].shape == (1, 3, 8, 8)
        assert inputs["num_tokens"].item() == 128
        return [np.zeros((1, 8, 8, 3)), np.zeros((1, 8, 8, 3)),
                np.ones((1, 8, 8)), np.ones((1,))]


@pytest.mark.parametrize("scale_name", ["scale", "metric_scale"])
def test_raw_moge_inputs_outputs(scale_name: str):
    """Сохраняются все четыре выхода без ложного метрического postprocessing."""
    result = infer_raw(FakeSession(scale_name), np.ones((1, 3, 8, 8)), num_tokens=128)
    assert result.points.shape == (1, 8, 8, 3)
    assert result.normal.shape == (1, 8, 8, 3)
    assert result.mask.shape == (1, 8, 8)


def test_raw_moge_rejects_bad_range():
    """Неверно нормированное RGB не передаётся модели молча."""
    with pytest.raises(ValueError):
        infer_raw(FakeSession(), np.full((1, 3, 8, 8), 255.))
