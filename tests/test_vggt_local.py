"""Ранние контракты VGGT без выделения GPU-памяти."""

from pathlib import Path
import pytest

from uirs.models.vggt_local import load_model, predict


def test_missing_source(tmp_path):
    """Отсутствующий код останавливает загрузку до CUDA-проверки."""
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path, tmp_path)


def test_missing_images(tmp_path):
    """Пустой набор изображений не вызывает импорт модели."""
    with pytest.raises(ValueError):
        predict(None, Path(), [])
