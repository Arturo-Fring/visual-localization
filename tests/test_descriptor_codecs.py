"""Математические контракты кодеков reference-дескрипторов."""

import numpy as np
import pytest

from uirs.research.descriptor_codecs import fit_codec


def test_pca_reference_only_and_rank():
    """PCA использует размерность эталона и отклоняет недопустимый ранг."""
    x = np.eye(4, dtype=np.float32)
    with pytest.raises(ValueError):
        fit_codec(x, "pca32")
    codec = fit_codec(np.eye(40, dtype=np.float32), "pca32")
    assert codec.encode(np.eye(40, dtype=np.float32)).shape == (40, 32)


def test_int8_roundtrip_direction():
    """Квантование сохраняет направление простого ненулевого вектора."""
    x = np.array([[1., 0.], [0., 1.]], dtype=np.float32)
    codec = fit_codec(x, "int8")
    assert codec.encode(x).dtype == np.int8
    assert np.allclose(codec.decoded_unit(codec.encode(x)), x)
