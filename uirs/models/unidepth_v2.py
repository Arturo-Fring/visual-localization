"""CPU-адаптер UniDepth V2 Small с явными выходами камеры и геометрии."""

from __future__ import annotations

from pathlib import Path
import numpy as np


def load_cpu_model(model_dir: Path, resolution_level: int = 0):
    """Загрузить локальный ViT-S без сетевых обращений, один раз на серию.

    `resolution_level=0` выбирает нижнюю границу числа внутренних пикселей;
    это снижает нагрузку, но меняет качество относительно режима автора.
    """
    if not (model_dir / "model.safetensors").is_file():
        raise FileNotFoundError(model_dir)
    if not 0 <= resolution_level < 10:
        raise ValueError("resolution_level должен быть в [0, 10)")
    import torch
    from unidepth.models import UniDepthV2

    torch.set_num_threads(1)
    model = UniDepthV2.from_pretrained(str(model_dir), local_files_only=True)
    model.resolution_level = resolution_level
    return model.eval().to("cpu")


def predict(model, rgb: np.ndarray) -> dict[str, np.ndarray]:
    """Предсказать depth/pointmap/rays/confidence/K и глубинные признаки.

    RGB — uint8 H×W×3. `depth` и `points` авторской модели заявлены в
    метрах в оптической системе X вправо, Y вниз, Z вперёд; K в пикселях
    исходного H×W. `depth_features` остаются в собственной сетке модели.
    Абсолютная точность масштаба требует проверки на датасете.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Ожидается RGB uint8 H×W×3")
    import torch

    tensor = torch.from_numpy(np.array(rgb, copy=True, order="C")).permute(2, 0, 1)
    with torch.inference_mode():
        result = model.infer(tensor)
    return {key: value.detach().cpu().numpy()
            for key, value in result.items() if isinstance(value, torch.Tensor)}
