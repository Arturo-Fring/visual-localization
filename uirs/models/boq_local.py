"""Глобальные признаки BoQ ResNet50 из сохранённых авторских весов."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


class BoQLocal:
    """Загрузить BoQ один раз; вход RGB uint8 H×W×3, выход вектор (16384,).

    Размер 384×384 и нормализация ImageNet повторяют сохранённый CPU-пилот.
    Дескриптор нормирован по L2; метрических координат он не содержит.
    """

    def __init__(self, source: Path, checkpoint: Path) -> None:
        import torch
        import torchvision.transforms as transforms
        from PIL import Image

        source = Path(source).resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        sys.path.insert(0, str(source))
        from hubconf import VPRModel
        from backbones import ResNet
        from boq import BoQ

        backbone = ResNet(backbone_name="resnet50", crop_last_block=True,
                          pretrained=False, unfreeze_n_blocks=0)
        self.model = VPRModel(backbone, BoQ(in_channels=backbone.out_channels,
                                           proj_channels=512, num_queries=64,
                                           num_layers=2, row_dim=32))
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((384, 384), interpolation=transforms.InterpolationMode.BICUBIC,
                              antialias=True),
            transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
        ])
        self._image_type = Image

    def infer(self, rgb: np.ndarray) -> np.ndarray:
        """Вычислить L2-нормированный глобальный вектор одного изображения."""
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("Ожидается RGB uint8 размера H×W×3")
        import torch

        image = self._image_type.fromarray(np.ascontiguousarray(rgb), mode="RGB")
        with torch.inference_mode():
            descriptor, _ = self.model(self.transform(image)[None])
        vector = descriptor[0].numpy().copy()
        return vector / np.linalg.norm(vector)
