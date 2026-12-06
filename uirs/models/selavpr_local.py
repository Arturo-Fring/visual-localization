"""Локальная SelaVPR MSLS с глобальными и плотными локальными признаками."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np

from uirs.research.gpu_preflight import require_cuda


def load_model(source: Path, checkpoint: Path):
    """Загрузить авторскую модель с безопасным чтением проверенного checkpoint.

    Исходный checkpoint содержит состояние оптимизатора; `mmap=True`
    позволяет не копировать его целиком в оперативную память. Ключи
    `module.*` принадлежат авторскому DataParallel и снимаются явно.
    """
    if not (source / "network.py").is_file() or not checkpoint.is_file():
        raise FileNotFoundError("Отсутствуют исходники или checkpoint SelaVPR")
    require_cuda(8.0, 5.0)
    import torch
    from torch.serialization import safe_globals

    sys.path.insert(0, str(source))
    from network import GeoLocalizationNet

    args = SimpleNamespace(registers=False, foundation_model_path=None,
                           resume=str(checkpoint), features_dim=1024)
    model = GeoLocalizationNet(args)
    allowed = [np.core.multiarray._reconstruct, np.core.multiarray.scalar,
               np.ndarray, np.dtype, type(np.dtype(np.float64))]
    with safe_globals(allowed):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    state = {key.removeprefix("module."): value
             for key, value in saved["model_state_dict"].items()}
    model.load_state_dict(state, strict=True)
    del saved, state
    return model.eval().to("cuda")


def describe(model, rgb: np.ndarray) -> dict[str, np.ndarray]:
    """Вернуть глобальный вектор и плотную карту локальных признаков.

    RGB uint8 H×W×3 масштабируется авторской схемой к 224×224;
    координаты локальной карты относятся к этому преобразованному кадру.
    Дескриптор не содержит метрической геометрии или оценки позы.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Ожидается RGB uint8 H×W×3")
    import torch
    from PIL import Image
    from torchvision import transforms

    transform = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
    ])
    tensor = transform(Image.fromarray(rgb))[None].to("cuda")
    with torch.inference_mode():
        local, global_ = model(tensor)
    return {"local": local[0].detach().float().cpu().numpy(),
            "global": global_[0].detach().float().cpu().numpy()}
