"""Проверки формы данных LoFTR и DISK без загрузки весов."""

import unittest
import numpy as np
import torch

from uirs.models.kornia_features import match_loftr, extract_disk


class _FakeLoftr:
    def __call__(self, images):
        assert images["image0"].shape == (1, 1, 16, 20)
        assert images["image1"].shape == (1, 1, 16, 20)
        return {"keypoints0": torch.tensor([[2., 3.]]),
                "keypoints1": torch.tensor([[4., 5.]]),
                "confidence": torch.tensor([.8])}


class _FakeDisk:
    def __call__(self, image, n):
        assert image.shape == (1, 3, 16, 20) and n == 7
        return [type("Features", (), {
            "keypoints": torch.tensor([[2., 3.]]),
            "descriptors": torch.ones((1, 128)),
        })()]


class KorniaAdaptersTests(unittest.TestCase):
    def test_explicit_outputs_and_reject_invalid_rgb(self):
        rgb = np.zeros((16, 20, 3), dtype=np.uint8)
        matches = match_loftr(rgb, rgb, model=_FakeLoftr())
        self.assertEqual(matches.points0.shape, (1, 2))
        self.assertEqual(matches.points1.shape, (1, 2))
        self.assertEqual(matches.confidence.shape, (1,))
        features = extract_disk(rgb, model=_FakeDisk(), max_features=7)
        self.assertEqual(features.keypoints.shape, (1, 2))
        self.assertEqual(features.descriptors.shape, (1, 128))
        with self.assertRaisesRegex(ValueError, "RGB"):
            match_loftr(rgb[:, :, 0], rgb, model=_FakeLoftr())


if __name__ == "__main__":
    unittest.main()
