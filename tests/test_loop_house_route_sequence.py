"""Оценка известных узлов не смешивает переходы с ошибками мест."""

from examples.library.compare_loop_house_route_sequence import evaluate


def test_known_accuracy_excludes_transition_and_missing_gt() -> None:
    """Отдельные edge/unknown кадры не меняют Top-1 известных узлов."""
    result = evaluate(["A", "B", "A"], ["A", "edge:A->B", None], ["A", "B"])
    assert result == {"known_count": 1, "top1": 1.}
