"""CPU-адаптер относительной глубины Depth Anything V2 Small.

Выход модели не является метрической глубиной; его масштаб и сдвиг
неизвестны и его нельзя напрямую подставлять в RGB-D PnP.
"""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np

from uirs.research.lab import hash_file


class DepthAnythingV2Small:
    """Один раз загрузить официальный ViT-S checkpoint и переиспользовать его."""

    def __init__(self, source: Path, weight: Path, expected_sha256: str):
        import torch

        if not (source / "depth_anything_v2/dpt.py").is_file():
            raise ValueError("Depth Anything V2 source is missing")
        if hash_file(weight) != expected_sha256:
            raise ValueError("Depth Anything V2 weight integrity failed")
        if torch.cuda.is_available():
            raise RuntimeError("Run with CUDA_VISIBLE_DEVICES='' for CPU-only inference")
        sys.path.insert(0, str(source))
        from depth_anything_v2.dpt import DepthAnythingV2

        self.model = DepthAnythingV2(
            encoder="vits", features=64, out_channels=[48, 96, 192, 384])
        self.model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True))
        self.model = self.model.eval().to("cpu")

    def predict(self, rgb: np.ndarray, *, input_size: int = 392) -> np.ndarray:
        """Вернуть карту H×W относительной глубины в пикселях RGB-входа.

        Вход RGB uint8 H×W×3. `input_size` задаёт разрешение внутренней
        обработки модели; результат интерполируется к исходному размеру.
        """
        import torch

        if (rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8
                or input_size <= 0):
            raise ValueError("Expected uint8 RGB H×W×3 and positive input size")
        with torch.inference_mode():
            prediction = self.model.infer_image(
                cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), input_size=input_size)
        if prediction.shape != rgb.shape[:2] or not np.isfinite(prediction).all():
            raise ValueError("Invalid relative-depth prediction")
        return prediction
