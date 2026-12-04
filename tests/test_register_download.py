"""Проверки центральной регистрации весов без дублирования байтов."""

import json
import os

import pytest

from scripts.lab_register_download import register


def test_register_uses_same_inode_and_is_repeatable(tmp_path) -> None:
    """Повторная регистрация сохраняет один payload и одну запись SHA."""
    root = tmp_path
    (root / ".lab/weights").mkdir(parents=True)
    (root / ".lab/weights/registry.json").write_text("[]")
    source = root / "model.bin"
    source.write_bytes(b"new-model")
    first = register(root, source, "https://example.test/model")
    second = register(root, source, "https://example.test/model")
    assert first["sha256"] == second["sha256"]
    assert os.stat(source).st_ino == os.stat(first["central_path"]).st_ino
    assert len(json.loads((root / ".lab/weights/registry.json").read_text())) == 1


def test_register_rejects_wrong_published_hash(tmp_path) -> None:
    """Ошибочный опубликованный SHA не создаёт канонический файл."""
    (tmp_path / ".lab/weights").mkdir(parents=True)
    (tmp_path / ".lab/weights/registry.json").write_text("[]")
    source = tmp_path / "model.bin"
    source.write_bytes(b"new-model")
    with pytest.raises(ValueError):
        register(tmp_path, source, "https://example.test/model", "0" * 64)
    assert list((tmp_path / ".lab/weights").glob("*.bin")) == []
