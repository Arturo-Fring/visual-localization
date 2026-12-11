import numpy as np

from uirs.methods.place_ranking import place_ranking, reciprocal_rank_fusion


def test_top_k_consumes_places_not_cameras():
    rgb = np.array([[.9, .88, .85, .7, .8]])
    scores, cameras = place_ranking(rgb, np.array([0, 0, 0, 1, 2]))
    np.testing.assert_array_equal(np.argsort(-scores)[0], [0, 2, 1])
    np.testing.assert_array_equal(cameras[0], [0, 3, 4])


def test_fusion_is_scale_independent_and_prefers_place_high_in_both_lists():
    a = np.array([[4., 3., 1., 0.]])
    b = np.array([[0., 3., 1., 4.]])
    # Model A favors P00 and model B P03. Both support P01 more than P02.
    result = reciprocal_rank_fusion([a, b])
    assert result[0, 1] > result[0, 2]
    np.testing.assert_allclose(result, reciprocal_rank_fusion([a * 100, b - 12]))
