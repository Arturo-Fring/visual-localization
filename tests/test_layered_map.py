"""A map layer may be replaced without copying images or changing other layers."""

import json
from pathlib import Path
import tempfile
import unittest

from uirs.research.layered_map import LayeredMap, MapLayerError, write_reference_observations
from uirs.research.lab import hash_file


class LayeredMapTests(unittest.TestCase):
    def test_v2_geometric_graph_references_observations_not_places(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            contents = {
                "places.json": {"areas": [{"id": "room"}]},
                "observations.json": {"frames": [
                    {"id": "a", "rgb": "a.png", "place": "room"},
                    {"id": "b", "rgb": "b.png", "place": "room"}]},
                "geometry.json": {"nodes": [{"id": "a"}, {"id": "b"}],
                    "edges": [{"source": "a", "target": "b", "shared_points": 7}]},
            }
            for name, value in contents.items():
                (root / name).write_text(json.dumps(value))
            manifest = {"schema_version": 2,
                "layers": {"places": "places.json", "observations": "observations.json",
                           "geometric_graphs": {"sfm": "geometry.json"}},
                "layer_sha256": {name: hash_file(root / name) for name in contents}}
            (root / "map.json").write_text(json.dumps(manifest))
            layered = LayeredMap.load(root / "map.json")
            self.assertEqual(layered.geometric_graph("sfm")["edges"][0]["shared_points"], 7)
            contents["geometry.json"]["edges"][0]["target"] = "missing"
            (root / "geometry.json").write_text(json.dumps(contents["geometry.json"]))
            manifest["layer_sha256"]["geometry.json"] = hash_file(root / "geometry.json")
            (root / "map.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(MapLayerError, "unknown observation"):
                LayeredMap.load(root / "map.json")

    def test_v2_geometric_pose_rejects_nonrigid_matrix(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            contents = {
                "places.json": {"areas": [{"id": "room"}]},
                "observations.json": {"frames": [
                    {"id": "a", "rgb": "a.png", "place": "room"},
                    {"id": "b", "rgb": "b.png", "place": "room"}]},
                "geometry.json": {"nodes": [{"id": "a"}, {"id": "b"}],
                    "edges": [{"source": "a", "target": "b", "status": "estimated",
                               "translation_scale": "unknown",
                               "T_second_first": [[-1, 0, 0, 0], [0, 1, 0, 0],
                                                  [0, 0, 1, 0], [0, 0, 0, 1]]}]},
            }
            for name, value in contents.items():
                (root / name).write_text(json.dumps(value))
            manifest = {"schema_version": 2,
                        "layers": {"places": "places.json", "observations": "observations.json",
                                   "geometric_graphs": {"pose": "geometry.json"}},
                        "layer_sha256": {name: hash_file(root / name) for name in contents}}
            (root / "map.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(MapLayerError, "SE\\(3\\)"):
                LayeredMap.load(root / "map.json")

    def test_v2_independent_visual_graphs_and_layer_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            contents = {
                "places.json": {"areas": [{"id": "a"}, {"id": "b"}]},
                "physical.json": {"physical_edges": []},
                "observations.json": {"frames": []},
                "vpr-a.json": {"nodes": ["a", "b"], "visual_adjacency": [[0, 1], [1, 0]]},
                "vpr-b.json": {"nodes": ["a", "b"], "visual_adjacency": [[0, 0], [0, 0]]},
            }
            for name, value in contents.items():
                (root / name).write_text(json.dumps(value))
            manifest = {
                "schema_version": 2,
                "layers": {"places": "places.json", "physical": "physical.json",
                           "observations": "observations.json",
                           "visual_graphs": {"first": "vpr-a.json", "second": "vpr-b.json"}},
                "default_visual_graph": "first",
                "layer_sha256": {name: hash_file(root / name) for name in contents},
            }
            (root / "map.json").write_text(json.dumps(manifest))
            layered = LayeredMap.load(root / "map.json")
            self.assertEqual(layered.visual_adjacency, ((0., 1.), (1., 0.)))
            self.assertEqual(layered.visual_graph("second"), ((0., 0.), (0., 0.)))
            (root / "vpr-b.json").write_text(json.dumps({"nodes": ["a", "b"],
                "visual_adjacency": [[0, 1], [1, 0]]}))
            with self.assertRaisesRegex(MapLayerError, "hash"):
                LayeredMap.load(root / "map.json")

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
