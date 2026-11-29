import unittest
from uirs.research.keyviews import greedy_cover


class KeyviewSelectionTests(unittest.TestCase):
    def test_disconnected_components_remain_represented(self):
        graph = {"a": {"b"}, "b": {"a", "c"}, "c": {"b"}, "d": set()}
        selected, covered = greedy_cover(graph, 2)
        self.assertEqual(selected, ["b", "d"])
        self.assertEqual(covered, set(graph))

    def test_zero_budget_and_invalid_edges(self):
        self.assertEqual(greedy_cover({"a": set()}, 0), ([], set()))
        with self.assertRaises(ValueError):
            greedy_cover({"a": {"missing"}}, 1)
