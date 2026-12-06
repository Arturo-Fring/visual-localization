"""Локальный адаптер Depth Anything 3 Small для одного или нескольких RGB-видов."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
import sys

import numpy as np


class DepthAnything3Small:
    """Загрузить авторскую модель один раз и сохранить все численные выходы."""

    def __init__(self, source: Path, model_dir: Path):
        """Использовать только локальный исходный код и файлы checkpoint."""
        if not (source / "src/depth_anything_3/api.py").is_file():
            raise FileNotFoundError(source / "src/depth_anything_3/api.py")
        if not (model_dir / "model.safetensors").is_file():
            raise FileNotFoundError(model_dir / "model.safetensors")
        sys.path.insert(0, str(source / "src"))
        from depth_anything_3.api import DepthAnything3

        self.model = DepthAnything3.from_pretrained(str(model_dir)).to("cpu").eval()

    def predict(self, images: list[np.ndarray], process_res: int = 224) -> dict[str, np.ndarray]:
        """Оценить виды RGB uint8 H×W×3 без передачи истинных камерных поз.

        Размер N входного списка сохраняется в первой оси глубины и
        камерных параметров. Масштаб определяется флагом is_metric модели;
        без него нельзя трактовать координаты как метры.
        """
        if not images or process_res <= 0 or any(
            image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8
            for image in images
        ):
            raise ValueError("Ожидается непустой список RGB uint8 H×W×3")
        prediction = self.model.inference(images, process_res=process_res)
        result = {field.name: value for field in fields(prediction)
                  if isinstance((value := getattr(prediction, field.name)), np.ndarray)}
        # Авторский OutputProcessor читает атрибут AddictDict через getattr.
        # Для отсутствующего ключа AddictDict создаёт пустой Dict вместо нуля.
        metric_flag = prediction.is_metric
        result["is_metric"] = np.asarray(
            int(metric_flag) if isinstance(metric_flag, (int, bool, np.integer)) else 0
        )
        if prediction.scale_factor is not None:
            result["scale_factor"] = np.asarray(prediction.scale_factor)
        if prediction.aux:
            for name, value in prediction.aux.items():
                if isinstance(value, np.ndarray):
                    result[f"aux_{name}"] = value
        return result
