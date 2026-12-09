#!/usr/bin/env python3
"""Извлечь BoQ на открытых Loop House сессиях с возобновляемым кэшем."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image

from uirs.models.boq_local import BoQLocal
from uirs.research.lab import hash_file
from uirs.research.resources import require_memory_headroom
from uirs.workflows.image_descriptors import encode_dataset


class BoQImageEncoder:
    """Связать авторский BoQ с покадровым интерфейсом сохранения признаков."""

    def __init__(self, source: Path, checkpoint: Path) -> None:
        self.model = BoQLocal(source, checkpoint)

    def encode(self, images: list[Image.Image]) -> np.ndarray:
        """Вернуть B×16384 глобальных дескрипторов без GT и depth."""
        return np.stack([self.model.infer(np.asarray(image.convert("RGB")))
                         for image in images])


def main() -> None:
    """Обработать reference и development на CPU при запасе RAM ≥4 ГиБ."""
    require_memory_headroom(min_available_gib=4.0, min_swap_free_gib=1.0)
    source = ROOT / ".lab/sources/Bag-of-Queries"
    checkpoint = ROOT / ".lab/downloads/boq-resnet50/resnet50_16384.pth"
    encoder = BoQImageEncoder(source, checkpoint)
    identity = {"method": "boq-resnet50-16384", "source": str(source),
                "checkpoint_sha256": hash_file(checkpoint),
                "adapter_sha256": hash_file(ROOT / "uirs/models/boq_local.py"),
                "preprocessing": "resize 384x384, ImageNet RGB, L2 descriptor",
                "device": "cpu"}
    result = encode_dataset(ROOT / ".lab/datasets/loop-house-v1",
                            ROOT / ".lab/features/loop-house-v1/boq",
                            encoder, identity, splits=("reference", "development"))
    print(result)


if __name__ == "__main__":
    main()
