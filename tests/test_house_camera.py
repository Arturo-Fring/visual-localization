import copy
import importlib.util
import math
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "house_camera", ROOT / "scripts/lab_house_camera.py"
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class CameraGeometryTests(unittest.TestCase):
    def test_blank_rgbd_gate_requires_both_missing_visual_and_depth(self):
        """Пустое изображение при подготовке данных не даёт ложный passed."""
        self.assertTrue(m.blank_rgbd_record({"rgb_std": 0., "valid_depth_fraction": 0.}))
        self.assertFalse(m.blank_rgbd_record({"rgb_std": 30., "valid_depth_fraction": 0.}))
        self.assertFalse(m.blank_rgbd_record({"rgb_std": 0., "valid_depth_fraction": .8}))

    def test_resume_keeps_only_unsaved_views_and_checks_existing_files(self):
        import json, tempfile
        from uirs.research.lab import hash_file

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("rgb.png", "depth.npy"):
                (root / name).write_bytes(b"fixture")
            (root / "config.json").write_text(
                json.dumps({"views": [{"id": "a"}, {"id": "b"}]})
            )
            (root / "observations.json").write_text(
                json.dumps(
                    [
                        {
                            "id": "a",
                            "rgb": "rgb.png",
                            "depth": "depth.npy",
                            "sha256": {
                                name: hash_file(root / name)
                                for name in ("rgb.png", "depth.npy")
                            },
                        }
                    ]
                )
            )
            self.assertEqual(m.remaining_config(root)["views"], [{"id": "b"}])
            (root / "depth.npy").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "damaged"):
                m.remaining_config(root)

    def test_synchronizer_rejects_stale_or_mismatched_timestamps(self):
        from types import SimpleNamespace

        def message(stamp):
            return SimpleNamespace(
                header=SimpleNamespace(stamp=SimpleNamespace(to_nsec=lambda: stamp))
            )

        sync = m.SynchronizedImages()
        sync.receive(message(100), "rgb")
        sync.receive(message(100), "depth")
        sync.receive(message(200), "rgb")
        sync.receive(message(201), "depth")
        with self.assertRaisesRegex(RuntimeError, "exact-timestamp"):
            sync.wait(150, 0.01, lambda: None)
        expected = message(200)
        sync.receive(expected, "depth")
        self.assertIs(sync.wait(150, 0.1, lambda: None)[1], expected)

    def test_optical_z_is_link_forward_and_world_translation_is_preserved(self):
        t = m.world_from_optical([1, 2, 3, 0, 0, 0])
        self.assertEqual([row[2] for row in t[:3]], [1, 0, 0])
        self.assertEqual([row[3] for row in t[:3]], [1, 2, 3])
        t = m.world_from_optical([0, 0, 0, 0, 0, math.pi / 2])
        self.assertAlmostEqual(t[0][2], 0, places=9)
        self.assertAlmostEqual(t[1][2], 1, places=9)
        self.assertAlmostEqual(
            sum(q * q for q in m.quaternion_from_rpy(0.2, 0.3, 0.4)), 1
        )

    def test_config_rejects_duplicate_ids_nonfinite_and_unbounded_camera(self):
        cfg = {
            "width": 320,
            "height": 240,
            "horizontal_fov": 1.2,
            "views": [{"id": "v001", "pose": [0, 0, 1, 0, 0, 0]}],
        }
        m.validate_views(cfg)
        changes = [
            {"views": cfg["views"] * 2},
            {"width": 4000},
            {"views": [{"id": "../escape", "pose": [0, 0, 1, 0, 0, 0]}]},
            {"views": [{"id": "x", "pose": [0, 0, float("nan"), 0, 0, 0]}]},
            {"views": [{"id": "x", "pose": [0, 0, -10, 0, 0, 0]}]},
        ]
        for change in changes:
            trial = copy.deepcopy(cfg)
            trial.update(change)
            with self.assertRaises(ValueError):
                m.validate_views(trial)

    def test_explicit_bounds_allow_larger_realistic_world(self):
        """Большой мир требует явных безопасных границ для поз камеры."""
        cfg = {"width": 320, "height": 240, "horizontal_fov": 1.2,
               "camera_xy_limit_m": 30, "camera_height_limit_m": 5,
               "views": [{"id": "corridor", "pose": [24, -18, 3, 0, 0, 0]}]}
        m.validate_views(cfg)
        cfg["camera_xy_limit_m"] = 0
        with self.assertRaises(ValueError):
            m.validate_views(cfg)
