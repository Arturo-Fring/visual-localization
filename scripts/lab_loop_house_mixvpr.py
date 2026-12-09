#!/usr/bin/env python3
"""Извлечь MixVPR на открытых Loop House сессиях с возобновляемым кэшем."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image

from uirs.models.mixvpr_local import MixVPRLocal
from uirs.research.lab import hash_file
from uirs.research.resources import require_memory_headroom
from uirs.workflows.image_descriptors import encode_dataset


class MixVPRImageEncoder:
    """Переиспользовать одну MixVPR при последовательном чтении RGB кадров."""

    def __init__(self, source: Path, checkpoint: Path) -> None:
        self.model = MixVPRLocal(source, checkpoint)

    def encode(self, images: list[Image.Image]) -> np.ndarray:
        """Вернуть B×512 дескрипторов единичной нормы без сохранения feature maps."""
        vectors = [self.model.infer(np.asarray(image.convert("RGB"))).descriptor
                   for image in images]
        array = np.stack(vectors)
        return array / np.linalg.norm(array, axis=1, keepdims=True)


def main() -> None:
    """Обработать только reference и development при запасе RAM не менее 4 ГиБ."""
    require_memory_headroom(min_available_gib=4.0, min_swap_free_gib=1.0)
    source = ROOT / ".lab/sources/MixVPR"
    checkpoint = ROOT / ".lab/downloads/mixvpr-resnet50-512/model.ckpt"
    encoder = MixVPRImageEncoder(source, checkpoint)
    identity = {"method": "mixvpr", "source": str(source),
                "checkpoint_sha256": hash_file(checkpoint),
                "adapter_sha256": hash_file(ROOT / "uirs/models/mixvpr_local.py"),
                "preprocessing": "author resize 320x320, ImageNet RGB, L2 descriptor",
                "device": "cpu"}
    result = encode_dataset(ROOT / ".lab/datasets/loop-house-v1",
                            ROOT / ".lab/features/loop-house-v1/mixvpr",
                            encoder, identity, splits=("reference", "development"))
    print(result)


if __name__ == "__main__":
    main()
