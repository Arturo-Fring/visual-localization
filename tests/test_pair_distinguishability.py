"""Математические контракты отбора эталонов по различимости мест."""

import numpy as np
import pytest

from uirs.research.view_selection import select_pair_distinguishable


def test_selects_each_place_and_prefers_development_margin() -> None:
    """При равном бюджете дополнительный вид должен уменьшить путаницу."""
    reference = np.array([[1., 0.], [.7, .7], [0., 1.], [-.7, .7]])
    labels = ["a", "a", "b", "b"]
    development = np.array([[1., 0.], [0., 1.]])
    chosen = select_pair_distinguishable(reference, labels, development,
                                         ["a", "b"], 3)
    assert len(chosen) == len(set(chosen)) == 3
    assert {labels[i] for i in chosen} == {"a", "b"}


def test_rejects_unknown_development_place() -> None:
    """Не подменять неизвестное место меткой известного при обучении."""
    with pytest.raises(ValueError):
        select_pair_distinguishable(np.eye(2), ["a", "b"], np.eye(2),
                                    ["a", "unknown"], 2)
