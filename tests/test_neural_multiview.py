"""Public RGB-only adapters must reject malformed inputs before loading models."""

from pathlib import Path

import pytest

from uirs.methods.neural_multiview import NeuralOptions, validate_neural_inputs


def test_neural_reconstruction_requires_aligned_safe_ids(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unique safe"):
        validate_neural_inputs([str(tmp_path / "a.png")], ["../escape"], tmp_path)
    with pytest.raises(ValueError, match="unique safe"):
        validate_neural_inputs([str(tmp_path / "a.png")], ["a", "b"], tmp_path)


def test_neural_options_bound_pair_count_and_image_size() -> None:
    with pytest.raises(ValueError, match="positive"):
        NeuralOptions(image_size=0)
    with pytest.raises(ValueError, match="views"):
        validate_neural_inputs(["a.png", "b.png", "c.png"], ["a", "b", "c"],
                               Path("/tmp"), NeuralOptions(max_views=2))
