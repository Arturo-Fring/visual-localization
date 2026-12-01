"""Рёбра совместной видимости отражают общие восстановленные ориентиры."""

import pytest

from uirs.research.geometric_graph import covisibility_edges


def test_covisibility_counts_unique_shared_landmarks() -> None:
    edges = covisibility_edges({"a": [1, 2, 2, 3], "b": [2, 3, 4], "c": [9]}, 2)
    assert edges == [{"source": "a", "target": "b", "shared_points": 2}]


def test_covisibility_rejects_nonpositive_threshold() -> None:
    with pytest.raises(ValueError, match="positive"):
        covisibility_edges({"a": []}, 0)
