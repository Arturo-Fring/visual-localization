"""Проверки независимых RGB-индексов и отделения оценочных меток."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.lab_index_bookstore_splits import index_splits


def make_capture(root: Path, identifier: str, payload: bytes) -> Path:
    """Создать минимальную запись с проверяемым SHA изображения."""
    root.mkdir()
    image = root / "rgb.png"
    image.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    (root / "observations.json").write_text(json.dumps([
        {"id": identifier, "rgb": "rgb.png", "sha256": {"rgb.png": digest}}
    ]))
    return root


def test_labels_stay_outside_encoder_index(tmp_path: Path) -> None:
    """Вход модели содержит непрозрачный ID, а место — отдельный файл."""
    ref = make_capture(tmp_path / "ref", "desk_yaw000", b"reference")
    qry = make_capture(tmp_path / "qry", "query_desk_yaw000", b"query")
    dataset, evaluation = tmp_path / "dataset", tmp_path / "evaluation"
    index_splits(ref, qry, dataset, evaluation)
    frame = json.loads((dataset / "query.json").read_text())["frames"][0]
    assert frame["id"] == "query_000"
    assert "desk" not in json.dumps(frame)
    labels = json.loads((evaluation / "labels.json").read_text())
    assert labels["query_000"]["place"] == "desk"


def test_cross_split_rgb_duplicates_rejected(tmp_path: Path) -> None:
    """Одинаковые байты между reference и query нарушают протокол."""
    ref = make_capture(tmp_path / "ref", "desk_yaw000", b"same")
    qry = make_capture(tmp_path / "qry", "query_desk_yaw000", b"same")
    with pytest.raises(ValueError, match="дубликаты"):
        index_splits(ref, qry, tmp_path / "dataset", tmp_path / "evaluation")
