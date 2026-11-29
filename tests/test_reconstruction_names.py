import sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from lab_geometry_models import image_identity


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


if __name__ == "__main__":
    unittest.main()
