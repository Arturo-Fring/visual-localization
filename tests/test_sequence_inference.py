import unittest
import numpy as np
from uirs.methods.sequence_inference import (
    transition_matrix,
    filter_sequence,
    viterbi_sequence,
)


class SequenceTests(unittest.TestCase):
    def test_transition_normalized_and_multihop(self):
        adjacency = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float)
        t = transition_matrix(adjacency, 2, 0.2)
        np.testing.assert_allclose(t.sum(axis=1), 1)
        self.assertGreater(t[0, 2], 0)
        self.assertLess(t[0, 2], t[0, 1])

    def test_same_emissions_graph_and_temporal_are_distinct(self):
        scores = np.array([[1, 0, 0], [0, 0.5, 0.8], [0, 0.5, 0.8]])
        chain = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float)
        physical = filter_sequence(
            scores, [0, 1, 2], chain, temperature=0.3, rate=0.1, recovery=0
        )
        temporal = filter_sequence(
            scores,
            [0, 1, 2],
            np.ones((3, 3)) - np.eye(3),
            temperature=0.3,
            rate=0.1,
            recovery=0,
        )
        self.assertFalse(np.allclose(physical, temporal))
        np.testing.assert_allclose(physical.sum(axis=1), 1)

    def test_recovery_from_wrong_initial_belief(self):
        scores = np.array([[0, 0, 1]] * 8, float)
        result = filter_sequence(
            scores,
            list(range(8)),
            np.zeros((3, 3)),
            temperature=0.1,
            rate=0.2,
            recovery=0.05,
            initial=np.array([1, 0, 0]),
        )
        self.assertGreater(result[-1, 2], 0.99)

    def test_viterbi_uses_future_and_validates_time(self):
        scores = np.array([[1, 0], [0, 1]], float)
        adj = np.ones((2, 2)) - np.eye(2)
        self.assertEqual(len(viterbi_sequence(scores, [0, 1], adj)), 2)
        with self.assertRaises(ValueError):
            filter_sequence(scores, [1, 0], adj)


if __name__ == "__main__":
    unittest.main()
