"""Контракты выбора карты и запрета утечки query в настройку."""

import numpy as np
import pytest

from uirs.research.view_selection import select_reference_views, select_place_balanced_views
from uirs.workflows.map_selection_study import freeze_maps, evaluate_frozen_maps
from uirs.research.place_discovery import cluster_observations


def test_selectors_keep_budget_and_are_repeatable():
    """Все методы возвращают уникальные эталоны заданного размера."""
    rng = np.random.default_rng(7)
    descriptors = rng.normal(size=(20, 6))
    positions = rng.normal(size=(20, 2))
    for method in ("uniform", "random", "visual_diversity", "facility",
                   "spatial_diversity", "combined"):
        first = select_reference_views(descriptors, 7, method, positions_xy=positions, seed=3)
        second = select_reference_views(descriptors, 7, method, positions_xy=positions, seed=3)
        assert first == second and len(set(first)) == 7
    with pytest.raises(ValueError):
        select_reference_views(descriptors, 7, "spatial_diversity")


def test_validation_freeze_is_independent_of_query():
    """Изменение query не может изменить выбранные ID и пороги validation."""
    reference = np.eye(4)
    validation = np.eye(4)
    labels = ["a", "b", "c", "d"]
    frozen = freeze_maps(reference, validation, labels, labels,
                         np.array([[0, 0], [1, 0], [0, 1], [1, 1]]), (2,))
    assert len(frozen) == 11
    assert frozen[-1].method == "full" and frozen[-1].indices == list(range(4))
    first = evaluate_frozen_maps(frozen, reference, validation, labels, labels)
    changed = evaluate_frozen_maps(frozen, reference, -validation, labels, labels)
    assert any(a["query_accuracy"] != b["query_accuracy"] for a, b in zip(first, changed))
    assert all(a["threshold"] == b["threshold"] for a, b in zip(first, changed))


def test_place_clustering_requires_reference_positions_only_when_used():
    """Визуальная кластеризация работает без поз; пространственная требует их."""
    descriptors = np.array([[1., 0.], [0.99, .01], [0., 1.], [.01, .99]])
    labels = cluster_observations(descriptors, 2)
    assert labels[0] == labels[1] and labels[2] == labels[3]
    with pytest.raises(ValueError):
        cluster_observations(descriptors, 2, spatial_weight=.5)


def test_balanced_selectors_keep_one_medoids_per_place():
    """При одинаковом бюджете все контроли сохраняют каждое место."""
    vectors = np.array([[1., 0.], [.99, .01], [.98, .02],
                        [0., 1.], [.01, .99], [.02, .98]])
    labels = ["a"] * 3 + ["b"] * 3
    for method in ("uniform", "random", "visual_diversity", "facility"):
        indices = select_place_balanced_views(vectors, labels, 4, method, seed=3)
        assert len(indices) == len(set(indices)) == 4
        assert {labels[index] for index in indices} == {"a", "b"}
