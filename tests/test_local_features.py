import unittest

import cv2
import numpy as np

from uirs.methods.local_features import extract_sift
from uirs.methods.feature_matching import sift_ratio_mutual


class LocalFeatureTests(unittest.TestCase):
    def test_sift_extractor_and_match_coordinates(self):
        rng = np.random.default_rng(4)
        image = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
        keypoints, descriptors = extract_sift(image)
        self.assertGreater(len(keypoints), 0)
        self.assertEqual(descriptors.shape, (len(keypoints), 128))
        first, second = sift_ratio_mutual((keypoints, descriptors),
                                          (keypoints, descriptors.copy()))
        self.assertEqual(first.shape[1], 2)
        self.assertEqual(first.shape, second.shape)
        self.assertGreater(len(first), 0)
        np.testing.assert_allclose(first, second)

    def test_empty_and_invalid_input(self):
        points = sift_ratio_mutual(([], None), ([], None))
        self.assertEqual(points[0].shape, (0, 2))
        with self.assertRaisesRegex(ValueError, "grayscale"):
            extract_sift(np.zeros((16, 16, 3), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "Ratio"):
            sift_ratio_mutual(([], None), ([], None), ratio=1)


if __name__ == "__main__":
    unittest.main()
