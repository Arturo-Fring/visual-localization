"""Локальная загрузка VGGT-1B и сохранение многовидовых выходов."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

from uirs.research.gpu_preflight import require_cuda


def load_model(source: Path, weight: Path):
    """Загрузить официальный VGGT-1B без сетевых обращений.

    `mmap=True` избегает дополнительного полного чтения checkpoint в RAM;
    сам модуль всё равно требует существенной RAM и VRAM. При отсутствии
    достаточного запаса выполнение останавливается до загрузки весов.
    """
    if not (source / "vggt/models/vggt.py").is_file() or not weight.is_file():
        raise FileNotFoundError("Отсутствуют локальные исходники VGGT или веса")
    require_cuda(10.0, 7.0)
    import torch

    sys.path.insert(0, str(source))
    from vggt.models.vggt import VGGT

    model = VGGT()
    state = torch.load(weight, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True)
    del state
    return model.eval().to(device="cuda")


def predict(model, source: Path, image_paths: list[Path]) -> dict[str, np.ndarray]:
    """Сохранить depth, pointmap, confidence и итерации поз для 1–2 RGB.

    Авторский preprocessing меняет разрешение и геометрию кадра; камеры
    и пиксельные выходы относятся к нему. `pose_enc` не является готовой
    матрицей SE(3), а масштаб облака без якоря неизвестен.
    """
    if not 1 <= len(image_paths) <= 2 or any(not path.is_file() for path in image_paths):
        raise ValueError("Нужны один или два существующих RGB-файла")
    import torch

    sys.path.insert(0, str(source))
    from vggt.utils.load_fn import load_and_preprocess_images

    images = load_and_preprocess_images([str(path) for path in image_paths]).to("cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        output = model(images)
    result = {key: value.detach().float().cpu().numpy()
              for key, value in output.items() if isinstance(value, torch.Tensor)}
    if isinstance(output.get("pose_enc_list"), list):
        for index, value in enumerate(output["pose_enc_list"]):
            result[f"pose_enc_iteration_{index}"] = value.detach().float().cpu().numpy()
    return result
