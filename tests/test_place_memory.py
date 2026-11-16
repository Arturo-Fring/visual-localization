"""No ROS, GPU, images or Torch needed: metadata contracts and composition."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from uirs.methods.material_coverage import material_coverage
from uirs.place_materials import MaterialFormatError, PlaceMaterialCatalog
from uirs.recordings import RecordingManifest
from uirs.topology import TopologicalMap
from uirs.workflows.inspect_place_memory import inspect_place_memory

ROOT = Path(__file__).resolve().parents[1]
MAP = ROOT / "examples/topology_demo/map.json"
MATERIALS = ROOT / "examples/place_memory_demo/materials.json"
RECORDING = ROOT / "examples/place_memory_demo/recording.json"


class PlaceMemoryTests(unittest.TestCase):
    def setUp(self):
        self.graph = TopologicalMap.from_file(MAP)

    def test_mixed_materials_without_loading_images(self):
        catalog = PlaceMaterialCatalog.from_file(MATERIALS, self.graph)
        self.assertEqual(len(catalog.for_place("room_a")), 4)
        self.assertEqual(len(catalog.for_place("junction")), 1)
        self.assertEqual(catalog.for_place("room_a", kind="point_cloud")[0].generated_by,
                         "mapanything:example")
        self.assertEqual(catalog.by_id("room_a_salad").source_material_ids, ("room_a_rgb_001",))
        self.assertIn("room_b", material_coverage(catalog)["rgb_image"]["covered_places"])
        self.assertIn("room_b", material_coverage(catalog)["point_cloud"]["missing_places"])

    def test_workflow_reports_separate_odometry_and_truth(self):
        report = inspect_place_memory(MAP, MATERIALS, recording_file=RECORDING)
        self.assertEqual(report["map"]["places"], 6)
        self.assertEqual(report["total_materials"], 6)
        self.assertIn("wheel_odometry", report["recording"]["sensor_streams"])
        self.assertEqual(report["recording"]["evaluation_only"], ["true_pose"])
        recorded = RecordingManifest.from_file(RECORDING)
        self.assertEqual(recorded.camera_setup["parent_frame"], "base_link")

    def test_unknown_place_escaping_path_and_unknown_source_are_rejected(self):
        template = json.loads(MATERIALS.read_text(encoding="utf-8"))
        changes = [
            {"place_ids": ["missing"]},
            {"file": "../outside.png"},
            {"source_material_ids": ["missing_source"]},
            {"source_material_ids": ["room_a_rgb_001"]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory) / "materials.json"
            for change in changes:
                with self.subTest(change=change):
                    content = json.loads(json.dumps(template))
                    content["materials"][0].update(change)
                    tmp.write_text(json.dumps(content), encoding="utf-8")
                    with self.assertRaises(MaterialFormatError):
                        PlaceMaterialCatalog.from_file(tmp, self.graph)

    def test_can_add_new_representation_without_schema_change(self):
        template = json.loads(MATERIALS.read_text(encoding="utf-8"))
        template["materials"].append({
            "id": "room_a_future_model",
            "kind": "new_uninvented_representation",
            "file": "derived/any.bin",
            "place_ids": ["room_a"],
            "source_material_ids": ["room_a_rgb_001"],
        })
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory) / "materials.json"
            tmp.write_text(json.dumps(template), encoding="utf-8")
            catalog = PlaceMaterialCatalog.from_file(tmp, self.graph)
            self.assertEqual(len(catalog.for_place("room_a", kind="new_uninvented_representation")), 1)

    def test_missing_actual_material_requires_check_files(self):
        PlaceMaterialCatalog.from_file(MATERIALS, self.graph)
        with self.assertRaises(MaterialFormatError):
            PlaceMaterialCatalog.from_file(MATERIALS, self.graph, check_files=True)

    def test_truth_cannot_masquerade_as_sensor_input(self):
        content = json.loads(RECORDING.read_text(encoding="utf-8"))
        content["streams"].append({
            "name": "leaked_truth",
            "kind": "ground_truth_pose",
            "file": "evaluation/leak.csv",
        })
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory) / "recording.json"
            tmp.write_text(json.dumps(content), encoding="utf-8")
            with self.assertRaises(MaterialFormatError):
                RecordingManifest.from_file(tmp)

    def test_duplicate_stream_name_is_rejected(self):
        content = json.loads(RECORDING.read_text(encoding="utf-8"))
        content["evaluation_only"][0]["name"] = "wheel_odometry"
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory) / "recording.json"
            tmp.write_text(json.dumps(content), encoding="utf-8")
            with self.assertRaises(MaterialFormatError):
                RecordingManifest.from_file(tmp)


if __name__ == "__main__":
    unittest.main()
