"""RGB-реконструкция проверяет входы до вызова конкретной модели."""

import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from uirs.research.lab import hash_file
from uirs.workflows.reconstruction import reconstruct_rgb


def test_dispatch_pycolmap_without_gt_or_depth() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        image = root / "rgb.png"
        image.write_bytes(b"fixture")
        rows = [{"id": "first", "rgb": str(image), "sha256": hash_file(image)}]
        camera = {"K": [100, 0, 0, 0, 100, 0, 0, 0, 1]}
        with patch("uirs.workflows.reconstruction.reconstruct_pycolmap", return_value={"poses": {}}) as method:
            assert reconstruct_rgb("pycolmap", rows, root, camera=camera) == {"poses": {}}
        assert method.call_args.args[:3] == ([str(image)], ["first"], root)
        rows[0]["sha256"] = "0" * 64
        with pytest.raises(ValueError, match="integrity"):
            reconstruct_rgb("pycolmap", rows, root, camera=camera)


def test_neural_method_requires_explicit_source_and_weights() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        image = root / "rgb.png"
        image.write_bytes(b"fixture")
        rows = [{"id": "first", "rgb": str(image), "sha256": hash_file(image)}]
        with pytest.raises(ValueError, match="source and weights"):
            reconstruct_rgb("mast3r", rows, root)
