"""Adapter contract independent of trained weights and scene data."""

import unittest
from pathlib import Path
from uirs.methods.vpr import ResNetGeMEncoder


class VPRTests(unittest.TestCase):
    def test_bad_dimensions_fail_before_loading_weights(self):
        with self.assertRaises(ValueError):
            ResNetGeMEncoder(Path("/missing"), Path("/missing"), width=0)


if __name__ == "__main__":
    unittest.main()
