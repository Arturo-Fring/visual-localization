"""Малые исчерпывающие эталоны для вероятностного вывода и отбора."""
from itertools import product, combinations

import numpy as np
from scipy.special import softmax

from uirs.methods.sequence_inference import filter_sequence, viterbi_sequence, transition_matrix
from uirs.research.view_selection import select_reference_views


def test_filter_and_viterbi_agree_with_complete_path_enumeration():
    """Сумма по всем путям даёт posterior; максимум — офлайн Viterbi."""
    scores = np.array([[.4, .1], [.2, .5], [.6, .3]])
    times = [0., .7, 2.]
    adjacency = np.array([[0., 1.], [1., 0.]])
    temperature, recovery, rate = .3, .04, .2
    emission = softmax(scores / temperature, axis=1)
    transitions = [(1-recovery)*transition_matrix(adjacency, dt, rate)+recovery/2
                   for dt in np.diff(times)]
    expected = []
    for length in range(1, 4):
        probabilities = []
        paths = list(product(range(2), repeat=length))
        for path in paths:
            p = emission[0, path[0]] / 2
            for i in range(1, length):
                p *= transitions[i-1][path[i-1], path[i]] * emission[i, path[i]]
            probabilities.append(p)
        posterior = np.array([sum(p for path, p in zip(paths, probabilities) if path[-1] == j)
                              for j in range(2)])
        expected.append(posterior/posterior.sum())
    actual = filter_sequence(scores, times, adjacency, temperature=temperature,
                             recovery=recovery, rate=rate)
    assert np.allclose(actual, expected)
    assert viterbi_sequence(scores, times, adjacency, temperature=temperature,
                            recovery=recovery, rate=rate) == list(paths[int(np.argmax(probabilities))])


def test_facility_shifted_objective_meets_greedy_bound_on_small_instances():
    """Сравнить с глобальным перебором, включая отрицательные cosine."""
    rng = np.random.default_rng(42)
    for _ in range(10):
        descriptors = rng.normal(size=(7, 3))
        unit = descriptors / np.linalg.norm(descriptors, axis=1, keepdims=True)
        similarity = 1 + np.clip(unit @ unit.T, -1, 1)
        def objective(indices):
            return similarity[:, list(indices)].max(axis=1).sum()
        selected = select_reference_views(descriptors, 3, 'facility')
        optimum = max(objective(c) for c in combinations(range(7), 3))
        assert objective(selected) >= (1-(1-1/3)**3)*optimum - 1e-10
