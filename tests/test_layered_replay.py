import importlib.util
from pathlib import Path
import unittest

import numpy as np

from uirs.research.evaluation import place_metrics
from uirs.research.layered_map import LayeredMap

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("replay", ROOT / "scripts/lab_replay_layered_map.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


class ReplayTests(unittest.TestCase):
    def test_validation_threshold_uses_only_known(self):
        reference = np.eye(2)
        validation = np.array([[1., 0.], [0., 1.], [0.5, 0.5]])
        value = replay.validation_rejection_threshold(
            validation, reference, ["a", "b"], ["a", "b"], [True, True, False])
        self.assertEqual(value, 1.)
        with self.assertRaisesRegex(ValueError, "known"):
            replay.validation_rejection_threshold(
                validation, reference, ["a", "b"], ["a", "b"], [False] * 3)

    def test_physical_lengths_exclude_visual_only_edge(self):
        layered = LayeredMap(
            places=({"id": "a"}, {"id": "b"}, {"id": "c"}),
            physical_edges=({"source": "a", "target": "b", "length_m": 2,
                             "traversal_status": "observed_both_directions"},),
            observations=(),
            visual_adjacency=((0., 0., 1.), (0., 0., 0.), (1., 0., 0.)),
        )
        lengths = replay.physical_lengths(layered)
        self.assertEqual(lengths[0, 1], 2)
        self.assertEqual(lengths[0, 2], 0)

    def test_metrics_reject_misalignment(self):
        with self.assertRaisesRegex(ValueError, "align"):
            place_metrics(["a"], [])
        result = place_metrics(["a", "unknown"], ["a", "b"])
        self.assertEqual(result["known_accuracy"], 0.5)
        self.assertEqual(result["known_reject_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
