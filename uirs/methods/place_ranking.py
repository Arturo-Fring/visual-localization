"""Visual rankings on fixed physical places, without pose or topology inputs."""

import numpy as np


def place_ranking(similarities, membership):
    """Return best visual score and witness camera per place in label order."""
    views = [np.flatnonzero(membership == p) for p in np.unique(membership)]
    cameras = np.column_stack([ids[similarities[:, ids].argmax(axis=1)] for ids in views])
    return np.take_along_axis(similarities, cameras, axis=1), cameras


def reciprocal_rank_fusion(place_scores):
    """Average reciprocal ranks of places, preserving one vote per encoder."""
    return reciprocal_rank_features(place_scores).mean(axis=2)


def reciprocal_rank_features(place_scores):
    return np.stack([1. / (np.argsort(rank_places(scores), axis=1) + 1) for scores in place_scores], axis=2)


def rank_places(scores):
    return np.argsort(-scores, axis=1, kind='stable')
