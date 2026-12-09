"""Согласование времени и меток только в оценочном слое."""

from scripts.lab_prepare_loop_house_route_dataset import nearest_motion, place_label


def test_motion_alignment_rejects_long_gap() -> None:
    """Вне записанной GT-траектории нельзя выдумывать истинную позу."""
    rows = [{"stamp": 1.}, {"stamp": 2.}]
    assert nearest_motion(1.2, rows) == rows[0]
    assert nearest_motion(3., rows) is None


def test_edge_label_preserves_travel_direction() -> None:
    """Точка между узлами получает ориентированную метку перехода."""
    route = {"node_ids": ["B", "A"], "waypoints": [[4., 0., 0.], [0., 0., 0.]]}
    assert place_label({"x": 2., "y": 0., "segment": 1}, route) == "edge:B->A"
