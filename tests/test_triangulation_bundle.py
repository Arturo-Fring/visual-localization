"""Синтетические проверки геометрии с известными точками и базисом камер."""

import numpy as np
import pytest

from uirs.geometry.triangulation import View, project, triangulate, triangulate_two
from uirs.geometry.tracks import FeatureId, build_tracks
from uirs.geometry.bundle_adjustment import optimize_bundle


def scene():
    """Создать три камеры с метрической базой и точки перед ними."""
    k = np.array([[500., 0, 320], [0, 500., 240], [0, 0, 1]])
    views = []
    for center in (0., 0.6, 1.2):
        matrix = np.eye(4)
        matrix[0, 3] = -center
        views.append(View(k, matrix))
    points = np.array([[x, y, z] for x in (-0.5, 0.0, 0.5)
                       for y in (-0.2, 0.2) for z in (3., 5.)])
    return views, points


def test_projection_and_triangulation():
    """Проверить проекции, двумерный и многовидовой DLT и знак глубины."""
    views, points = scene()
    for point in points:
        obs = [(view, project(point[None], view)[0][0]) for view in views]
        pair = triangulate_two(*obs[0], *obs[1])
        multi = triangulate(obs)
        assert np.allclose(pair.point_world, point, atol=1e-8)
        assert np.allclose(multi.point_world, point, atol=1e-8)
        assert multi.positive_depth and multi.minimum_angle_deg > 1
        assert np.max(multi.errors_px) < 1e-8
    assert not project(np.array([[0., 0., -1.]]), views[0])[1][0]


def test_tracks_detect_conflicting_features():
    """Транзитивные пары создают трек; несовместимые признаки отвергаются."""
    a, b, c = FeatureId('a', 1), FeatureId('b', 2), FeatureId('c', 3)
    assert build_tracks([(a, b), (b, c)]) == [[a, b, c]]
    with pytest.raises(ValueError):
        build_tracks([(a, b), (b, FeatureId('a', 4))])


def test_zero_baseline_cannot_triangulate_a_finite_point():
    """Повтор одного пикселя не определяет глубину, даже при конечном DLT."""
    view = View(np.eye(3), np.eye(4))
    with pytest.raises(ValueError, match="Degenerate"):
        triangulate([(view, np.zeros(2)), (view, np.zeros(2))])


def test_repeated_view_does_not_invalidate_other_baseline():
    """Дублирующий ракурс допустим, если другие камеры определяют точку."""
    views, points = scene()
    obs = [(v, project(points[:1], v)[0][0]) for v in views]
    assert np.allclose(triangulate([obs[0], *obs]).point_world, points[0])


def test_bundle_reduces_noise_and_preserves_gauge():
    """BA уменьшает шум репроекции, фиксируя базу безмасштабной сцены."""
    views, points = scene()
    rng = np.random.default_rng(42)
    observations = [(i, j, project(point[None], view)[0][0] + rng.normal(0, .35, 2))
                    for i, view in enumerate(views) for j, point in enumerate(points)]
    noisy_points = points + rng.normal(0, .09, points.shape)
    result = optimize_bundle(views, noisy_points, observations,
                             translation_scale='unknown', max_evaluations=50)
    assert result.final_rms_px < result.initial_rms_px * .15
    assert np.allclose(result.views[0].T_camera_world, views[0].T_camera_world)
    assert np.allclose(result.views[1].T_camera_world, views[1].T_camera_world)
    assert np.median(np.linalg.norm(result.points_world - points, axis=1)) < .07
    metric = optimize_bundle(views, noisy_points, observations,
                             translation_scale='metric', max_evaluations=30)
    assert np.allclose(metric.views[1].T_camera_world, views[1].T_camera_world)
    assert metric.final_rms_px < metric.initial_rms_px
