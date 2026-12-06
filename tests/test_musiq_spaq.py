"""Ранние контракты MUSIQ SPAQ без загрузки TensorFlow."""

from pathlib import Path
import pytest

from uirs.models.musiq_spaq import MusiqSpaq


def test_missing_model(tmp_path):
    """Локальный SavedModel обязателен для воспроизводимого inference."""
    with pytest.raises(FileNotFoundError):
        MusiqSpaq(tmp_path)


def test_empty_image():
    """Пустые байты не передаются в TensorFlow."""
    model = object.__new__(MusiqSpaq)
    with pytest.raises(ValueError):
        model.score_bytes(b"")
