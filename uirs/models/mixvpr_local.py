"""Локальный MixVPR: глобальный дескриптор и пространственная карта ResNet50."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class MixVPROutput:
    """Дескриптор (512,) единичной нормы и карта признаков (1024, 20, 20)."""

    descriptor: np.ndarray
    feature_map: np.ndarray


class MixVPRLocal:
    """Один раз загрузить авторские веса и обрабатывать RGB uint8 на CPU.

    Размер 320×320 и нормализация ImageNet совпадают с авторским demo.py.
    Признаки не имеют метрической шкалы и не задают координаты мира.
    """

    def __init__(self, source: Path, checkpoint: Path) -> None:
        import torch
        import torchvision.transforms as transforms
        from PIL import Image

        source = Path(source).resolve()
        checkpoint = Path(checkpoint).resolve()
        if not (source / "models/backbones/resnet.py").is_file():
            raise FileNotFoundError(source)
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        sys.path.insert(0, str(source))
        from models.aggregators.mixvpr import MixVPR
        from models.backbones.resnet import ResNet

        class Network(torch.nn.Module):
            """Сохранить имена backbone/aggregator из авторского checkpoint."""

            def __init__(self) -> None:
                super().__init__()
                self.backbone = ResNet("resnet50", pretrained=False, layers_to_crop=[4])
                self.aggregator = MixVPR(1024, 20, 20, 256, 4, 1, 2)

        self.model = Network()
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict(weights, strict=True)
        self.model.eval()
        self.transform = transforms.Compose([
            transforms.Resize((320, 320), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        self._image_type = Image

    def infer(self, rgb: np.ndarray) -> MixVPROutput:
        """Вернуть глобальный дескриптор и карту признаков для RGB H×W×3.

        Изменение размера до 320×320 сохраняет авторский вход, но может
        исказить соотношение сторон. Карта содержит признаки до MixVPR.
        """
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("Ожидается RGB uint8 размера H×W×3")
        import torch

        image = self._image_type.fromarray(np.ascontiguousarray(rgb), mode="RGB")
        tensor = self.transform(image).unsqueeze(0)
        with torch.inference_mode():
            feature_map = self.model.backbone(tensor)
            descriptor = self.model.aggregator(feature_map)
        return MixVPROutput(
            descriptor=descriptor[0].numpy().copy(),
            feature_map=feature_map[0].numpy().copy(),
        )
