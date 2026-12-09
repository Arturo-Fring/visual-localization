"""Контракты направленных прототипов и переходов."""

import numpy as np

from uirs.maps.directed_places import directional_prototypes, directed_transition_groups


def test_opposite_yaws_keep_separate_prototypes() -> None:
    """Разные азимуты одного места не должны преждевременно усредняться."""
    vectors = np.array([[1., 0.], [0., 1.]])
    result, labels, sectors = directional_prototypes(vectors, ["A", "A"], [0., 3.14])
    assert result.shape == (2, 2)
    assert labels == ["A", "A"]
    assert sectors[0] != sectors[1]


def test_reverse_transitions_have_distinct_keys() -> None:
    """Проходы A→B и B→A содержат разные наблюдения."""
    groups = directed_transition_groups([
        {"id": "f", "planned_place": "transition", "route_edge": ["A", "B"]},
        {"id": "r", "planned_place": "transition", "route_edge": ["B", "A"]},
        {"id": "p", "planned_place": "A", "route_edge": ["A", "B"]},
    ])
    assert groups == {"A->B": ["f"], "B->A": ["r"]}
