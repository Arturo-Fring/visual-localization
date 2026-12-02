"""Проверки отбора по реальным множествам SfM-ориентиров."""

import pytest

from uirs.research.keyviews import greedy_landmark_cover, landmark_coverage


def test_unique_and_repeated_landmark_objectives_differ() -> None:
    tracks = {"a": [1, 2, 3], "b": [1, 2, 3], "c": [4, 5]}
    assert greedy_landmark_cover(tracks, 2) == ["a", "c"]
    assert greedy_landmark_cover(tracks, 2, saturation=2) == ["a", "b"]
    assert landmark_coverage(tracks, ["a", "c"]) == 1
    assert landmark_coverage(tracks, ["a", "b"], required_views=2) == pytest.approx(3 / 5)


def test_invalid_landmark_selection() -> None:
    with pytest.raises(ValueError):
        greedy_landmark_cover({"a": [1]}, -1)
    with pytest.raises(ValueError):
        landmark_coverage({"a": [1]}, ["missing"])
