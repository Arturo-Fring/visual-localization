import numpy as np

from uirs.methods.place_evidence import conditional_fit, impostor_evidence, place_log_evidence, select_by_risk, visibility_evidence


def test_appearance_average_is_unchanged_by_duplicate_views():
    a = place_log_evidence(np.array([[.9, .8]]), np.array([0, 1]))
    b = place_log_evidence(np.array([[.9, .9, .8]]), np.array([0, 0, 1]))
    np.testing.assert_allclose(a, b)


def test_visibility_uses_only_incident_edges():
    logits = np.array([[0., 2., 4.]])
    adjacency = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]])
    result = visibility_evidence(logits, adjacency)
    np.testing.assert_allclose(result[0, :2], [2, 0])
    assert 2 < result[0, 2] < 4


def test_repeated_reference_scores_offer_less_impostor_evidence():
    gallery = np.array([[1., .4, .9], [.4, 1., .2], [.9, .2, 1.]])
    result = impostor_evidence(np.array([[.7, .7, .7]]), gallery, np.eye(3, dtype=bool))
    assert result[0, 1] > result[0, 0]


def test_graph_loss_operates_only_on_supported_places():
    xy = np.arange(4.)
    costs = abs(xy[:, None] - xy)
    probs = np.array([[.49, .01, .33, .17]])
    assert select_by_risk(probs, costs, budget=3)[0] == 2


def test_no_geometry_is_neutral_for_every_place():
    features = np.array([[[2., 0.], [1., 0.]], [[1., 0.], [2., 0.]]])
    weights = conditional_fit(features, np.array([0, 1]))
    assert weights[0] > 0
    assert weights[1] == 0
