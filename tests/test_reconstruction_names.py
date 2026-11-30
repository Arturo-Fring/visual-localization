import sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from lab_geometry_models import image_identity
from uirs.methods.multiview import ColmapOptions, validate_reconstruction_inputs


class NamesTests(unittest.TestCase):
    def test_resolved_rgb_names_remain_distinct(self):
        paths = ["/data/views/a/rgb.png", "/data/views/b/rgb.png"]
        self.assertEqual(
            image_identity(
                "../data/views/b/rgb.png", Path("/images"), paths, ["a", "b"]
            ),
            "b",
        )

    def test_unknown_image_rejected(self):
        with self.assertRaises(ValueError):
            image_identity("unknown.png", Path("/images"), ["/data/a.png"], ["a"])

    def test_reconstruction_ids_and_parameters_checked_before_side_effects(self):
        with self.assertRaisesRegex(ValueError, "unique safe"):
            validate_reconstruction_inputs(["/a.png", "/b.png"], ["same", "same"])
        with self.assertRaisesRegex(ValueError, "unique safe"):
            validate_reconstruction_inputs(["/a.png"], ["../escape"])
        with self.assertRaisesRegex(ValueError, "positive"):
            ColmapOptions(max_num_features=0)
        self.assertEqual(ColmapOptions(max_num_features=1024).max_num_features, 1024)


if __name__ == "__main__":
    unittest.main()
