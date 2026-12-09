"""Контракты оценки VPR без объединения переходных наблюдений в место."""

import numpy as np
import pytest

from uirs.evaluation.place_retrieval import place_scores, retrieval_report


def test_unique_place_topk_and_confusion() -> None:
    """Два ракурса одного места занимают одно место в рейтинге."""
    reference = np.array([[1., 0.], [1., 0.], [0., 1.]])
    places, scores = place_scores(reference, ["A", "A", "B"],
                                  np.array([[0., 1.], [1., 0.]]))
    result = retrieval_report(places, scores, ["B", "B"], ["q0", "q1"])
    assert result["topk"] == {"1": .5, "3": 1., "5": 1.}
    assert result["confusion"][result["labels"].index("B")][result["labels"].index("A")] == 1
    assert result["competitors"] == [{"truth": "B", "predicted": "A", "count": 1}]


def test_transition_is_not_a_reference_place() -> None:
    """Переходы имеют разные рёбра и не образуют один класс."""
    with pytest.raises(ValueError, match="transition"):
        place_scores(np.array([[1., 0.]]), ["transition"], np.array([[1., 0.]]))


def test_unknown_query_excluded_from_known_topk() -> None:
    """Неизвестный запрос виден в отчёте, но не искажает точность известных."""
    report = retrieval_report(["A", "B"], np.array([[.9, .1], [.2, .8]]),
                              ["A", "edge:A:B"], ["q0", "q1"])
    assert report["topk"]["1"] == 1.
    assert report["unknown_count"] == 1
