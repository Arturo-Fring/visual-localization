"""Проверки предпросмотра RGB-D без запуска Gazebo."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image


def load_preview_module():
    """Загрузить CLI как модуль для проверки импортируемой основной функции."""
    path = Path(__file__).resolve().parents[1] / "scripts/lab_scene_preview.py"
    spec = importlib.util.spec_from_file_location("lab_scene_preview", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_blank_capture_is_not_accepted_as_scene_preview(tmp_path: Path) -> None:
    """Формально сохранённый серый фон не доказывает работу RGB-D камеры."""
    capture = tmp_path / "capture"
    capture.mkdir()
    Image.fromarray(np.full((4, 5, 3), 178, dtype=np.uint8)).save(capture / "rgb.png")
    np.save(capture / "depth.npy", np.full((4, 5), np.nan, dtype=np.float32))
    (capture / "observations.json").write_text(json.dumps([
        {"id": "empty", "rgb": "rgb.png", "depth": "depth.npy"}
    ]))
    result = load_preview_module().summarize_capture(capture, tmp_path / "out")
    assert not result["all_views_nonblank"]
    assert result["views"][0]["valid_depth_fraction"] == 0
    assert (tmp_path / "out/rgb-contact.png").is_file()
