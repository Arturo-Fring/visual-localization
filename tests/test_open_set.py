"""Контракты калибровки отказа и множеств мест."""

import numpy as np
import pytest

from uirs.methods.open_set import apply_rejection, calibrate_known_threshold, prediction_sets


def test_known_quantile_rejects_below_threshold() -> None:
    """Нижняя квантиль известных scores задаёт единое правило отказа."""
    threshold = calibrate_known_threshold(np.array([.1, .2, .3, .4]), .25)
    assert threshold == pytest.approx(.175)
    assert apply_rejection(["a", "b"], np.array([.17, .18]), threshold) == ["unknown", "b"]


def test_prediction_sets_use_per_place_support() -> None:
    """Калибровка по истинному месту не подменяется максимумом всех мест."""
    calibration = np.array([[.9, .1], [.8, .2], [.1, .8], [.2, .7]])
    names = ["a", "b"]
    truth = ["a", "a", "b", "b"]
    test = np.array([[.85, .75], [.3, .2], [.1, .9]])
    sets, threshold = prediction_sets(calibration, truth, test, names, .25)
    assert threshold == pytest.approx(.775)
    assert sets == [["a"], [], ["b"]]
    with pytest.raises(ValueError):
        prediction_sets(calibration, ["unknown"] * 4, test, names, .25)
