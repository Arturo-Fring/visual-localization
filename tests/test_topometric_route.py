"""Математические контракты памяти наблюдений направленного перехода."""

import numpy as np
import pytest

from uirs.maps.topometric_route import TopometricRoute


def test_match_reports_position_inside_edge() -> None:
    """Кадр на 3 м от начала восьмиметрового маршрута даёт долю 0,75."""
    route = TopometricRoute(("A", "B", "C"), np.array([0., 4., 8.]),
                            ("first", "middle", "last"), np.array([0., 3., 8.]),
                            np.eye(3))
    match = route.match(np.array([0., 4., 0.]))
    assert match.reference_id == "middle"
    assert match.from_node == "A" and match.to_node == "B"
    assert match.arc_length_m == 3.
    assert match.edge_fraction == pytest.approx(.75)
    assert route.nearest_node_s(match.arc_length_m) == 4.


def test_map_rejects_nonmonotonic_metric_positions() -> None:
    """Память маршрута не допускает обратный порядок метрических координат."""
    with pytest.raises(ValueError):
        TopometricRoute(("A", "B"), np.array([0., 4.]),
                        ("one", "two"), np.array([3., 2.]), np.eye(2))


def test_query_dimension_and_zero_norm_rejected() -> None:
    """Некорректный признак не превращается в уверенное место."""
    route = TopometricRoute(("A", "B"), np.array([0., 1.]),
                            ("one",), np.array([.5]), np.array([[1., 0.]]))
    with pytest.raises(ValueError):
        route.match(np.array([0., 0.]))
    with pytest.raises(ValueError):
        route.match(np.array([1., 0., 0.]))
