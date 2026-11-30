"""A map layer may be replaced without copying images or changing other layers."""

import json
from pathlib import Path
import tempfile
import unittest

from uirs.research.layered_map import LayeredMap, MapLayerError, write_reference_observations


class LayeredMapTests(unittest.TestCase):
    def test_load_independent_layers_and_reject_visual_as_physical(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "places.json").write_text(json.dumps({"areas": [{"id": "a"}, {"id": "b"}]}))
            (root / "physical.json").write_text(json.dumps({"physical_edges": [
                {"source": "a", "target": "b", "length_m": 2,
                 "traversal_status": "observed_both_directions", "bidirectional": True}
            ]}))
            (root / "visual.json").write_text(json.dumps({"nodes": ["a", "b"],
                "visual_adjacency": [[0, 1], [1, 0]], "visual_threshold": .8}))
            (root / "observations.json").write_text(json.dumps({"frames": [
                {"id": "r:0", "rgb": "images/a.png", "place": "a"}
            ]}))
            (root / "map.json").write_text(json.dumps({"schema_version": 1,
                "layers": {"places": "places.json", "physical": "physical.json",
                           "visual": "visual.json", "observations": "observations.json"}}))
            layered = LayeredMap.load(root / "map.json")
            self.assertEqual(layered.place_ids, ("a", "b"))
            self.assertEqual(layered.physical_graph.shortest_path("a", "b").node_ids,
                             ("a", "b"))
            self.assertEqual(layered.visual_adjacency, ((0.0, 1.0), (1.0, 0.0)))
            self.assertEqual(layered.observations[0]["id"], "r:0")
            (root / "physical.json").write_text(json.dumps({"physical_edges": []}))
            layered = LayeredMap.load(root / "map.json")
            with self.assertRaisesRegex(Exception, "route|path|No route"):
                layered.physical_graph.shortest_path("a", "b")

    def test_invalid_references_and_unsafe_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "places.json").write_text(json.dumps({"areas": [{"id": "a"}]}))
            (root / "observations.json").write_text(json.dumps({"frames": [
                {"id": "r:0", "place": "missing", "rgb": "x.png"}
            ]}))
            manifest = {"schema_version": 1, "layers": {
                "places": "places.json", "observations": "observations.json"}}
            (root / "map.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(MapLayerError, "unknown place"):
                LayeredMap.load(root / "map.json")
            manifest["layers"]["places"] = "../places.json"
            (root / "map.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(MapLayerError, "relative"):
                LayeredMap.load(root / "map.json")

    def test_reference_authoring_keeps_only_place_not_pose(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "observations.json"
            write_reference_observations(
                [{"id": "r:0", "rgb": "image.png", "rgb_sha256": "abc"}],
                [{"id": "r:0", "place": "a", "x": 3, "yaw": 1}], output)
            self.assertEqual(json.loads(output.read_text())["frames"], [
                {"id": "r:0", "rgb": "image.png", "rgb_sha256": "abc", "place": "a"}])
            with self.assertRaisesRegex(MapLayerError, "matching unique"):
                write_reference_observations([], [{"id": "query:0", "place": "a"}], output)


if __name__ == "__main__":
    unittest.main()
