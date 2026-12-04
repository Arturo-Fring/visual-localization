"""Локальный CPU-адаптер глобального дескриптора BoQ ResNet50."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


class BoQResNet50:
    """Один раз загрузить авторскую модель и вычислять RGB-дескрипторы."""

    def __init__(self, source: Path, checkpoint: Path):
        """Использовать локальные исходники и checkpoint без сетевых обращений."""
        if not (source / "hubconf.py").is_file():
            raise FileNotFoundError(source / "hubconf.py")
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        import torch
        import torchvision.transforms as transforms
        sys.path.insert(0, str(source))
        from hubconf import VPRModel
        from backbones import ResNet
        from boq import BoQ

        torch.set_num_threads(1)
        backbone = ResNet(backbone_name="resnet50", crop_last_block=True,
                          pretrained=False, unfreeze_n_blocks=0)
        model = VPRModel(backbone, BoQ(in_channels=backbone.out_channels,
                                       proj_channels=512, num_queries=64,
                                       num_layers=2, row_dim=32))
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        self.model = model.eval()
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((384, 384), interpolation=transforms.InterpolationMode.BICUBIC,
                              antialias=True),
            transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
        ])

    def describe(self, rgb: np.ndarray) -> np.ndarray:
        """Вернуть L2-нормированный вектор D для RGB uint8 H×W×3."""
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("Ожидается изображение RGB uint8 H×W×3")
        import torch
        from PIL import Image

        with torch.inference_mode():
            descriptor, _ = self.model(self.transform(Image.fromarray(rgb))[None])
        return descriptor[0].cpu().numpy()
