import numpy as np

from uirs.research.localization_coverage import exact_cover, shortlist


def test_uncoverable_rows_are_reported_separately():
    edges = np.array([[1, 0], [1, 1], [0, 0]], dtype=bool)
    assert exact_cover(edges, budget=1) == [0]
    assert exact_cover(edges) == [0]


def test_shortlist_can_accept_wrong_before_correct_and_recover_with_a_smaller_map():
    similarity = np.array([[0.9, 0.8, 0.7]])
    accepted = np.array([[False, True, True]])
    correct = np.array([[False, False, True]])
    assert shortlist(similarity, accepted, correct, [0, 1, 2], k=2).tolist() == [1]
    assert shortlist(similarity, accepted, correct, [0, 2], k=2).tolist() == [2]
    assert shortlist(similarity, accepted, correct, [0], k=2).tolist() == [0]
