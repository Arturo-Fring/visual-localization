"""Place-level observation scores and graph-based decisions for an unknown start."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax


def place_log_evidence(scores, membership, temperature=.07):
    """Marginalize mutually exclusive reference views with a uniform within-place prior."""
    values = scores / temperature
    return np.column_stack([logsumexp(values[:, membership == label], axis=1) - np.log(np.sum(membership == label))
                            for label in np.unique(membership)])


def visibility_evidence(logits, adjacency):
    """Average likelihoods only over graph neighbors. Isolated places receive neutral evidence."""
    neutral = logsumexp(logits, axis=1) - np.log(logits.shape[1])
    return np.column_stack([logsumexp(logits[:, mask], axis=1) - np.log(mask.sum()) if mask.any() else neutral
                            for mask in np.asarray(adjacency, dtype=bool)])


def impostor_evidence(query, reference, excluded):
    """Smoothed empirical tail rarity of each visual match among eligible reference views."""
    novelty = np.empty_like(query, dtype=float)
    for i, mask in enumerate(~np.asarray(excluded, dtype=bool)):
        background = np.sort(reference[mask, i])
        above = len(background) - np.searchsorted(background, query[:, i], side='left')
        novelty[:, i] = -np.log((1 + above) / (1 + len(background)))
    return novelty


def conditional_fit(features, labels):
    """Fit shared nonnegative evidence weights using L2-regularized conditional log likelihood."""
    scale = np.sqrt(np.mean((features - features.mean(axis=1, keepdims=True)) ** 2, axis=(0, 1)))
    scale = np.where(scale > 1e-8, scale, 1.)
    x = features / scale
    n = np.arange(len(labels))

    def objective(weights):
        score = x @ weights
        loss = np.sum(logsumexp(score, axis=1) - score[n, labels]) + .5 * weights @ weights
        derivative = softmax(score, axis=1)
        derivative[n, labels] -= 1.
        gradient = np.einsum('np,npf->f', derivative, x) + weights
        return loss, gradient

    fitted = minimize(objective, np.zeros(x.shape[-1]), jac=True, method='L-BFGS-B', bounds=[(0., None)] * x.shape[-1])
    if not fitted.success:
        raise RuntimeError(fitted.message)
    return fitted.x / scale


def select_by_risk(probabilities, loss, budget=3):
    """Minimize expected graph loss within the most strongly supported visual places."""
    choices = np.argsort(-probabilities, axis=1, kind='stable')[:, :budget]
    risk = probabilities @ loss.T
    rank = np.take_along_axis(risk, choices, axis=1).argmin(axis=1)
    return choices[np.arange(len(choices)), rank]
