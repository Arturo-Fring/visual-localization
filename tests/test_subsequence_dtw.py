"""Проверки причинного маршрута DTW и направления движения."""

import numpy as np
import pytest

from uirs.methods.subsequence_dtw import match_route


def test_forward_reverse_and_stops() -> None:
    """Тот же эталонный маршрут узнаётся вперёд, назад и при остановке."""
    reference = np.eye(6)
    forward = match_route(reference[1:5], reference)
    reverse = match_route(reference[4:0:-1], reference)
    stopped = match_route(np.stack([reference[2]] * 3), reference)
    assert (forward.reference_index, forward.direction) == (4, "forward")
    assert (reverse.reference_index, reverse.direction) == (1, "reverse")
    assert stopped.reference_index == 2
    assert forward.cost == reverse.cost == stopped.cost == 0.


def test_input_is_not_modified_and_invalid_rejected() -> None:
    """Нормализация не меняет кэш дескрипторов исследователя."""
    reference = np.eye(3) * 2
    before = reference.copy()
    match_route(reference[:2], reference)
    np.testing.assert_array_equal(reference, before)
    with pytest.raises(ValueError):
        match_route(np.zeros((1, 3)), reference)
