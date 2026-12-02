"""RGB-наблюдение проверяет файл и единообразно читает два формата SHA."""

import tempfile
from pathlib import Path
import unittest

import cv2
import numpy as np

from uirs.datasets.rgb_images import RgbObservation
from uirs.research.lab import hash_file


class RgbObservationTests(unittest.TestCase):
    def test_hash_and_pixel_convention(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rgb.png"
            cv2.imwrite(str(path), np.full((8, 10, 3), [1, 2, 3], dtype=np.uint8))
            row = {"id": "a", "rgb": str(path), "rgb_sha256": hash_file(path)}
            observation = RgbObservation.from_mapping(row)
            self.assertEqual(observation.load().shape, (8, 10, 3))
            self.assertEqual(observation.load()[0, 0].tolist(), [3, 2, 1])
            self.assertEqual(observation.load(resize=(5, 4)).shape, (4, 5, 3))
            row["rgb_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "integrity"):
                RgbObservation.from_mapping(row).load()


if __name__ == "__main__":
    unittest.main()
