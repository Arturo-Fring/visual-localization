"""Проверки на стандартной библиотеке без ROS, GPU, сети, Torch и реальных кадров."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from uirs.topology import MapFormatError, NoRouteError, TopologicalMap, load_references

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples" / "topology_demo"


class TopologyTests(unittest.TestCase):
    def setUp(self):
        self.graph = TopologicalMap.from_file(DEMO / "map.json")

    def test_demo_route_and_cost(self):
        self.assertEqual(self.graph.shortest_path("room_a", "room_b").node_ids,
                         ("room_a", "junction", "hall_e", "room_b"))
        self.assertEqual(self.graph.shortest_path("room_a", "room_b").total_cost, 4)
        self.assertFalse(self.graph.has_connection("room_a", "room_b"))

    def test_known_start_is_not_camera_localization(self):
        self.assertEqual(self.graph.shortest_path("room_a", "room_a").node_ids, ("room_a",))
        self.assertEqual(self.graph.shortest_path("room_a", "room_a").total_cost, 0)
        with self.assertRaises(KeyError):
            self.graph.shortest_path("unknown", "room_a")

    def test_one_way_and_disconnected(self):
        graph = TopologicalMap([{"id": "a"}, {"id": "b"}, {"id": "c"}],
                               [{"source": "a", "target": "b", "cost": 2, "bidirectional": False}])
        self.assertEqual(graph.shortest_path("a", "b").total_cost, 2)
        with self.assertRaises(NoRouteError):
            graph.shortest_path("b", "a")
        with self.assertRaises(NoRouteError):
            graph.shortest_path("a", "c")

    def test_prefers_shorter_weighted_path(self):
        graph = TopologicalMap([{"id": k} for k in ("a", "b", "c")], [
            {"source": "a", "target": "b", "cost": 9},
            {"source": "a", "target": "c", "cost": 1},
            {"source": "c", "target": "b", "cost": 2},
        ])
        self.assertEqual(graph.shortest_path("a", "b").node_ids, ("a", "c", "b"))
        self.assertEqual(graph.shortest_path("a", "b").total_cost, 3)

    def test_invalid_nodes_or_edges(self):
        valid_nodes = [{"id": "a"}, {"id": "b"}]
        invalid = [
            (valid_nodes + [{"id": "a"}], []),
            (valid_nodes, [{"source": "a", "target": "missing", "cost": 1}]),
            (valid_nodes, [{"source": "a", "target": "a", "cost": 1}]),
            (valid_nodes, [{"source": "a", "target": "b", "cost": 0}]),
            (valid_nodes, [{"source": "a", "target": "b", "cost": -1}]),
            (valid_nodes, [{"source": "a", "target": "b", "cost": float("nan")}]),
            (valid_nodes, [{"source": "a", "target": "b", "cost": True}]),
            (valid_nodes, [{"source": "a", "target": "b", "cost": 1, "bidirectional": "true"}]),
            (valid_nodes, [
                {"source": "a", "target": "b", "cost": 1},
                {"source": "b", "target": "a", "cost": 1},
            ]),
        ]
        for nodes, edges in invalid:
            with self.subTest(nodes=nodes, edges=edges), self.assertRaises(MapFormatError):
                TopologicalMap(nodes, edges)

    def test_invalid_map_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "map.json"
            p.write_text(json.dumps({"schema_version": 999, "nodes": [{"id": "a"}], "edges": []}))
            with self.assertRaises(MapFormatError):
                TopologicalMap.from_file(p)

    def test_reference_metadata_without_images(self):
        refs = load_references(DEMO / "references.csv", self.graph)
        self.assertEqual(len(refs), 9)
        self.assertEqual(len([r for r in refs if r.node_id == "room_a"]), 2)
        with self.assertRaises(MapFormatError):
            load_references(DEMO / "references.csv", self.graph, check_images=True)

    def test_reference_validation_and_yaw(self):
        fields = ("image_path", "node_id", "camera_yaw_deg", "run_id", "timestamp")
        good = {"image_path": "images/frame.png", "node_id": "room_a", "camera_yaw_deg": "450", "run_id": "ref01", "timestamp": "1"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "references.csv"

            def write(rows):
                with path.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)

            write([good])
            self.assertEqual(load_references(path, self.graph)[0].camera_yaw_deg, 90)
            for change in (
                {"node_id": "missing"}, {"camera_yaw_deg": "NaN"},
                {"camera_yaw_deg": "oops"}, {"image_path": "../escape.png"},
                {"run_id": ""},
            ):
                with self.subTest(change=change):
                    write([{**good, **change}])
                    with self.assertRaises(MapFormatError):
                        load_references(path, self.graph)
            write([good, good])
            with self.assertRaises(MapFormatError):
                load_references(path, self.graph)


if __name__ == "__main__":
    unittest.main()
