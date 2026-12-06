"""R2D2: разреженные признаки и плотные карты надёжности на CPU."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class R2D2Output:
    """Точки N×3 (x,y,diameter), дескрипторы N×128 и оценки N."""

    keypoints: np.ndarray
    descriptors: np.ndarray
    scores: np.ndarray
    reliability: np.ndarray
    repeatability: np.ndarray


class R2D2Local:
    """Загрузить авторскую сеть один раз без выполнения строки из checkpoint.

    `reliability` и `repeatability` — плотные карты H×W в диапазоне [0,1]
    при исходном разрешении. Пиксельные координаты x,y относятся к
    исходному RGB. Диаметр задан в пикселях, не в метрах.
    """

    def __init__(self, source: Path, checkpoint: Path) -> None:
        import torch

        source = Path(source).resolve()
        if not (source / "nets/patchnet.py").is_file():
            raise FileNotFoundError(source)
        sys.path.insert(0, str(source))
        from nets.patchnet import Quad_L2Net_ConfCFS
        from extract import NonMaxSuppression, extract_multiscale

        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state.get("net") != "Quad_L2Net_ConfCFS()":
            raise ValueError("Неизвестная архитектура checkpoint R2D2")
        model = Quad_L2Net_ConfCFS()
        model.load_state_dict({key.removeprefix("module."): value
                               for key, value in state["state_dict"].items()}, strict=True)
        self.model = model.eval()
        self.detector = NonMaxSuppression(rel_thr=.7, rep_thr=.7)
        self.extract_multiscale = extract_multiscale

    def infer(self, rgb: np.ndarray, top_k: int = 1000) -> R2D2Output:
        """Выделить до `top_k` точек и плотные карты из RGB uint8 H×W×3.

        Многомасштабное извлечение повторяет авторские пороги, но
        ограничивает максимальный размер 640 пикселями ради CPU/RAM.
        Плотные карты вычисляются на исходном масштабе отдельно.
        """
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or top_k < 1:
            raise ValueError("Ожидается RGB uint8 H×W×3 и top_k >= 1")
        import torch
        import torchvision.transforms as transforms
        from PIL import Image

        transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(
            [.485, .456, .406], [.229, .224, .225])])
        image = Image.fromarray(np.ascontiguousarray(rgb), mode="RGB")
        tensor = transform(image).unsqueeze(0)
        with torch.inference_mode():
            maps = self.model(imgs=[tensor])
            points, descriptors, scores = self.extract_multiscale(
                self.model, tensor, self.detector, min_size=256, max_size=640)
        indices = torch.argsort(scores, descending=True)[:top_k]
        return R2D2Output(
            keypoints=points[indices].numpy(),
            descriptors=descriptors[indices].numpy(),
            scores=scores[indices].numpy(),
            reliability=maps["reliability"][0][0, 0].numpy().copy(),
            repeatability=maps["repeatability"][0][0, 0].numpy().copy(),
        )
