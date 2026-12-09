"""Проверки независимой оценки карты при исчезновении классов мест."""

from __future__ import annotations

import numpy as np

from uirs.evaluation.place_retrieval import reference_subset_report


def test_missing_place_counts_as_query_failure() -> None:
    """Метрика не должна исключать запросы места без выбранного эталона."""
    reference = np.eye(3)
    query = np.eye(3)
    report = reference_subset_report(reference, ["a", "b", "c"], query,
                                     ["a", "b", "c"], ["q0", "q1", "q2"],
                                     [0, 1])
    assert report["missing_reference_places"] == ["c"]
    assert report["query_count"] == 3
    assert report["topk"]["1"] == 2 / 3
    assert report["topk"]["3"] == 2 / 3
    assert report["reference_per_place"] == {"a": 1, "b": 1, "c": 0}
