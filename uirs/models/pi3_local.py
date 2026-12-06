"""Локальная загрузка Pi3 и Pi3X с контролируемым CUDA inference."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

from uirs.research.gpu_preflight import require_cuda


def load_model(source: Path, weight: Path, variant: str):
    """Загрузить авторские веса Pi3 или Pi3X один раз на единственную GPU.

    Загрузка safetensors временно держит и модель, и state_dict в RAM.
    Для Pi3X требуется свободный запас не менее 12 GiB; это ограничение
    защищает хост от прежнего исчерпания оперативной памяти.
    """
    if variant not in {"pi3", "pi3x"}:
        raise ValueError("variant должен быть pi3 или pi3x")
    if not (source / "pi3/models/pi3.py").is_file() or not weight.is_file():
        raise FileNotFoundError("Отсутствуют локальные исходники Pi3 или веса")
    require_cuda(10.0 if variant == "pi3" else 12.0,
                 5.5 if variant == "pi3" else 7.0)
    import torch
    from safetensors.torch import load_file

    sys.path.insert(0, str(source))
    if variant == "pi3":
        from pi3.models.pi3 import Pi3
        model = Pi3()
    else:
        from pi3.models.pi3x import Pi3X
        model = Pi3X()
    state = load_file(str(weight), device="cpu")
    model.load_state_dict(state, strict=True)
    del state
    # Авторский forward отключает autocast в геометрических головах;
    # сохранение FP32 весов этих голов исключает неявную смену точности.
    return model.eval().to(device="cuda")


def predict(model, images: list[np.ndarray], pixel_limit: int = 150_000) -> dict[str, np.ndarray]:
    """Предсказать точки, позы и confidence для RGB uint8 N×H×W×3.

    Вход одинаково масштабируется до кратных 14 размеров и диапазона
    [0,1] по авторской схеме. Без внешнего метрического якоря перенос и
    координаты точек имеют неизвестный масштаб. Пиксельные координаты
    выходов относятся к преобразованному разрешению.
    """
    if not images or len(images) > 2 or pixel_limit < 14 * 14 or any(
        image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8
        for image in images
    ):
        raise ValueError("Ожидаются один или два RGB uint8 кадра")
    import math
    import torch
    from PIL import Image
    from torchvision.transforms import ToTensor

    height, width = images[0].shape[:2]
    scale = math.sqrt(pixel_limit / (height * width))
    target_w = max(1, round(width * scale / 14)) * 14
    target_h = max(1, round(height * scale / 14)) * 14
    while target_w * target_h > pixel_limit:
        if target_w > 14 and (target_h == 14 or target_w / target_h > width / height):
            target_w -= 14
        else:
            target_h -= 14
    tensor = torch.stack([
        ToTensor()(Image.fromarray(image).resize((target_w, target_h), Image.Resampling.LANCZOS))
        for image in images
    ])[None].to("cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        output = model(tensor)
    result = {key: value[0].detach().float().cpu().numpy()
              for key, value in output.items() if isinstance(value, torch.Tensor)}
    result["processed_hw"] = np.asarray([target_h, target_w], dtype=np.int32)
    return result
