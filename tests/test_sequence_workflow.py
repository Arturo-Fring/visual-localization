import unittest
import numpy as np
from uirs.workflows.sequence_localization import (
    node_scores,
    reference_visual_graph,
    infer_all,
)


class WorkflowTests(unittest.TestCase):
    def test_missing_place_cannot_silently_be_zero(self):
        with self.assertRaises(ValueError):
            node_scores(np.ones((2, 1)), ["a"], ["a", "b"])

    def test_visual_nonphysical_edge_retained(self):
        vectors = np.array([[1, 0], [0, 1], [1, 0.0]])
        graph = reference_visual_graph(vectors, ["a", "b", "c"], ["a", "b", "c"], 0.9)
        self.assertEqual(graph[0, 2], 1)
        self.assertEqual(graph[0, 1], 0)

    def test_inference_has_no_truth_input_and_separate_controls(self):
        scores = np.array([[1, 0, 0], [0, 0.6, 1], [0, 0.6, 1]])
        lengths = np.array([[0, 2, 0], [2, 0, 2], [0, 2, 0.0]])
        result = infer_all(
            scores, [0, 1, 2], lengths, np.zeros((3, 3)), [0, 0.1, 0.2], temperature=0.3
        )
        self.assertEqual(len(result), 7)
        self.assertFalse(result["physical_viterbi"]["causal"])
        self.assertFalse(
            np.allclose(
                result["physical"]["posterior"], result["temporal"]["posterior"]
            )
        )
        for item in result.values():
            if item["posterior"] is not None:
                np.testing.assert_allclose(item["posterior"].sum(axis=1), 1)



class IdentityTests(unittest.TestCase):
    def test_reference_order_and_duplicates_rejected(self):
        from uirs.workflows.sequence_localization import aligned_reference_labels
        observations=[{'id':'one','place':'west'},{'id':'two','place':'east'}]
        self.assertEqual(aligned_reference_labels(observations,['one','two']),['west','east'])
        with self.assertRaises(ValueError):aligned_reference_labels(observations,['two','one'])
        with self.assertRaises(ValueError):aligned_reference_labels([observations[0]]*2,['one','one'])

if __name__ == "__main__":
    unittest.main()
