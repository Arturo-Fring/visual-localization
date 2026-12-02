"""Проверить границу изображения и кэша небольшим детерминированным encoder."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from uirs.research.lab import hash_file
from uirs.workflows.image_descriptors import encode_dataset


class TwoBinEncoder:
    def __init__(self) -> None:
        self.calls = 0

    def encode(self, images: list[Image.Image]) -> np.ndarray:
        self.calls += 1
        return np.array([[1.0, 0.0] for _ in images], dtype=np.float32)


class DescriptorCacheTests(unittest.TestCase):
    def test_reuses_identical_pixels_across_splits_and_runs(self):
        with tempfile.TemporaryDirectory() as temp:
            dataset, output = Path(temp) / "data", Path(temp) / "features"
            dataset.mkdir()
            image = dataset / "frame.png"
            Image.new("RGB", (2, 2), (20, 40, 60)).save(image)
            frame = {"id": "frame-1", "rgb": str(image), "rgb_sha256": hash_file(image)}
            for split in ("reference", "validation", "query"):
                (dataset / f"{split}.json").write_text(json.dumps({"frames": [frame]}))
            encoder = TwoBinEncoder()
            first = encode_dataset(dataset, output, encoder, {"method": "two-bin"})
            self.assertEqual((first["computed_descriptors"], first["reused_descriptors"]), (1, 2))
            self.assertEqual(encoder.calls, 1)
            for split in ("reference", "validation", "query"):
                np.testing.assert_array_equal(np.load(output / f"{split}.npy"), [[1, 0]])
                info = json.loads((output / f"{split}.json").read_text())
                self.assertEqual(info["ids"], ["frame-1"])
                self.assertEqual(info["input_sha256"], hash_file(dataset / f"{split}.json"))
            second = encode_dataset(dataset, output, encoder, {"method": "two-bin"})
            self.assertEqual((second["computed_descriptors"], second["reused_descriptors"]), (0, 3))
            self.assertEqual(encoder.calls, 1)
            with self.assertRaisesRegex(ValueError, "Model/adapter changed"):
                encode_dataset(dataset, output, encoder, {"method": "other"})
            cached = output / "frames" / (hash_file(image) + ".npy")
            np.save(cached, np.array([4.0, 0.0]))
            with self.assertRaisesRegex(ValueError, "Corrupted descriptor"):
                encode_dataset(dataset, output, encoder, {"method": "two-bin"})

    def test_changed_input_pixels_rejected_before_encoding(self):
        with tempfile.TemporaryDirectory() as temp:
            dataset, output = Path(temp) / "data", Path(temp) / "features"
            dataset.mkdir()
            image = dataset / "frame.png"
            Image.new("RGB", (2, 2), (20, 40, 60)).save(image)
            (dataset / "reference.json").write_text(json.dumps({"frames": [
                {"id": "a", "rgb": str(image), "rgb_sha256": "wrong"}
            ]}))
            encoder = TwoBinEncoder()
            with self.assertRaisesRegex(ValueError, "Image changed"):
                encode_dataset(dataset, output, encoder, {"method": "two-bin"},
                               splits=("reference",))
            self.assertEqual(encoder.calls, 0)


if __name__ == "__main__":
    unittest.main()
