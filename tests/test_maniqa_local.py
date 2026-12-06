"""Проверки воспроизводимого CPU-патча и контракта входа MANIQA."""

from pathlib import Path

import numpy as np
import pytest

from uirs.models.maniqa_local import MANIQALocal, prepare_cpu_source


def test_cpu_patch_keeps_original_and_is_repeatable(tmp_path: Path) -> None:
    """Исправленные строки создаются в копии без изменения авторского файла."""
    source = tmp_path / "source"
    (source / "models").mkdir(parents=True)
    original = ("vit = timm.create_model('vit_base_patch8_224', pretrained=True)\n"
                "score = torch.tensor([]).cuda()\n").encode()
    (source / "models/maniqa.py").write_bytes(original)
    (source / "models/swin.py").write_text("# Исходный Swin-файл\n")
    derived = prepare_cpu_source(source, tmp_path / "derived")
    patched = (derived / "models/maniqa.py").read_text()
    assert "pretrained=False" in patched
    assert "torch.empty(0, device=x.device)" in patched
    assert (source / "models/maniqa.py").read_bytes() == original
    prepare_cpu_source(source, tmp_path / "derived")
    assert (derived / "models/maniqa.py").read_text() == patched


def test_rejects_small_or_wrong_rgb_before_torch() -> None:
    """Не подавать несовместимый crop на авторский ViT 224×224."""
    model = object.__new__(MANIQALocal)
    with pytest.raises(ValueError):
        model.predict(np.zeros((100, 100, 3), np.uint8))
    with pytest.raises(ValueError):
        model.predict(np.zeros((224, 224, 3), np.float32))
