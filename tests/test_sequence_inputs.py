import unittest
import numpy as np
from uirs.methods.sequence_inference import (
    distance_transition,
    filter_sequence,
    transition_matrix,
)


class InputTests(unittest.TestCase):
    def test_reject_nonfinite_parameters_and_empty_states(self):
        for parameter in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                transition_matrix(np.eye(2), parameter)
            with self.assertRaises(ValueError):
                filter_sequence(
                    np.ones((2, 2)), [0, 1], np.eye(2), temperature=parameter
                )
        with self.assertRaises(ValueError):
            filter_sequence(np.empty((2, 0)), [0, 1], np.empty((0, 0)))

    def test_distance_graph_validated(self):
        for graph in (
            np.ones((2, 3)),
            np.array([[0, -1], [-1, 0]]),
            np.array([[0, np.nan], [1, 0]]),
        ):
            with self.assertRaises(ValueError):
                distance_transition(graph, 1)
        with self.assertRaises(ValueError):
            distance_transition(np.eye(2), -1)

    def test_distance_self_edges_ignored_and_rows_normalized(self):
        graph = np.array([[5, 2], [2, 7]], float)
        result = distance_transition(graph, 1)
        np.testing.assert_allclose(result.sum(axis=1), 1)
        np.testing.assert_allclose(
            result, distance_transition(np.array([[0, 2], [2, 0]]), 1)
        )


if __name__ == "__main__":
    unittest.main()

class NumericalTests(unittest.TestCase):
    def test_strong_emission_does_not_destroy_hard_prior(self):
        result=filter_sequence(np.array([[0.,100.]]),[0.],np.zeros((2,2)),initial=np.array([1.,0.]),recovery=0)
        np.testing.assert_allclose(result,[[1.,0.]])
    def test_single_frame_still_validates_graph_and_rate(self):
        with self.assertRaises(ValueError):filter_sequence(np.ones((1,2)),[0.],np.full((2,2),-1.))
        with self.assertRaises(ValueError):filter_sequence(np.ones((1,2)),[0.],np.eye(2),rate=float('nan'))
