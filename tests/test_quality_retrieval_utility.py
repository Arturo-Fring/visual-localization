"""Проверить ранговую корреляцию при одинаковых значениях качества."""

import numpy as np

from examples.library.quality_vs_retrieval_utility import rank_correlation


def test_spearman_uses_average_tied_ranks() -> None:
    """Монотонность и противоположный порядок сохраняются при совпадениях."""
    values = np.array([1., 1., 2., 3.])
    assert np.isclose(rank_correlation(values, values), 1.)
    assert np.isclose(rank_correlation(values, -values), -1.)
    assert rank_correlation(values, np.ones(4)) is None
