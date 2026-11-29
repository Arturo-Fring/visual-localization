import unittest
import numpy as np
from uirs.research.localization import (
    area_label,
    select_views,
    rank_places,
    visual_graph,
    validate_physical_edges,
)


class LocalizationTests(unittest.TestCase):
    def test_area_boundaries_and_unknown(self):
        areas = [{"id": "a", "bounds_xy": [0, 0, 1, 1]}]
        self.assertEqual(area_label(0.5, 0.5, areas), "a")
        self.assertEqual(area_label(1, 1, areas), "unknown")

    def test_exact_budget_even_when_graph_saturates(self):
        scores = np.ones((5, 5)) * 20
        selected = select_views(scores, 4, "greedy", 8)
        self.assertEqual(len(selected), 4)
        self.assertEqual(len(set(selected)), 4)

    def test_graph_threshold_and_no_self_edges(self):
        graph = visual_graph(np.array([[50, 8], [8, 50]]), 9)
        self.assertEqual(graph, {"0": set(), "1": set()})

    def test_ranking_zero_reject_and_max_node_aggregation(self):
        self.assertEqual(rank_places([0, 0], ["a", "b"], 1)["prediction"], "unknown")
        result = rank_places([3, 6, 5], ["a", "a", "b"], 4)
        self.assertEqual(result["ranking"], ["a", "b"])
        self.assertEqual(result["prediction"], "a")

    def test_zero_evidence_places_are_not_recall_candidates(self):
        self.assertEqual(rank_places([5, 0, 0], ["a", "b", "c"], 1)["ranking"], ["a"])
        self.assertEqual(rank_places([0, 0], ["a", "b"], 1)["ranking"], [])

    def test_physical_evidence_must_exist_and_match_hash(self):
        with self.assertRaises(ValueError):
            validate_physical_edges(
                ["a", "b"],
                [
                    {
                        "source": "a",
                        "target": "b",
                        "evidence_kind": "robot_traversal",
                        "evidence_path": "/missing/trace.json",
                        "evidence_sha256": "0" * 64,
                    }
                ],
            )

    def test_unverified_visual_edge_cannot_be_physical(self):
        with self.assertRaises(ValueError):
            validate_physical_edges(
                ["a", "b"],
                [{"source": "a", "target": "b", "evidence_kind": "visual_similarity"}],
            )


if __name__ == "__main__":
    unittest.main()
