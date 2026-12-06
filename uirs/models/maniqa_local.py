"""Изолированный CPU-адаптер MANIQA с явной минимальной правкой исходника."""

from __future__ import annotations

import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class MANIQAOutput:
    """Средний score, оценки отдельных crop и ViT-токены первого crop."""

    score: float
    crop_scores: np.ndarray
    vit_tokens: np.ndarray


def prepare_cpu_source(source: Path, derived: Path) -> Path:
    """Скопировать только два model-файла и исправить две CPU-несовместимости.

    Авторский checkpoint содержит ViT, поэтому `pretrained=False` не
    меняет загруженные параметры. `torch.empty(..., device=x.device)`
    заменяет жёсткий CUDA-вызов для аккумулятора score. Оригинальный
    checkout остаётся без изменений; повторный вызов идемпотентен.
    """
    source = Path(source).resolve()
    target = Path(derived).resolve() / "models"
    original = (source / "models/maniqa.py").read_text()
    old_pretrained = "timm.create_model('vit_base_patch8_224', pretrained=True)"
    old_score = "score = torch.tensor([]).cuda()"
    if original.count(old_pretrained) != 1 or original.count(old_score) != 1:
        raise ValueError("Авторский исходник изменился: CPU-патч требует проверки")
    target.mkdir(parents=True, exist_ok=True)
    (target / "__init__.py").write_text("\"\"\"Локальная копия двух авторских model-файлов для CPU.\"\"\"\n")
    patched = original.replace(old_pretrained,
                               "timm.create_model('vit_base_patch8_224', pretrained=False)")
    patched = patched.replace(old_score, "score = torch.empty(0, device=x.device)")
    (target / "maniqa.py").write_text(patched)
    shutil.copyfile(source / "models/swin.py", target / "swin.py")
    return target.parent


class MANIQALocal:
    """Один раз загрузить авторские веса и оценивать RGB на CPU.

    Score получен моделью качества Koniq10k и не является вероятностью
    правильной локализации. 224×224 crop не сохраняет полное поле зрения.
    """

    def __init__(self, source: Path, checkpoint: Path, derived: Path) -> None:
        import torch

        source = Path(source).resolve()
        patch_root = prepare_cpu_source(source, derived)
        if "models" in sys.modules:
            raise RuntimeError("MANIQA требуется отдельный процесс без другого пакета models")
        sys.path.insert(0, str(source))
        sys.path.insert(0, str(patch_root))
        from models.maniqa import MANIQA

        self.model = MANIQA(embed_dim=768, num_outputs=1, dim_mlp=768,
                            patch_size=8, img_size=224, window_size=4,
                            depths=[2, 2], num_heads=[4, 4], num_tab=2,
                            scale=.8)
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict(weights, strict=True)
        self.model.eval()

    def predict(self, rgb: np.ndarray, *, num_crops: int = 5,
                seed: int = 20) -> MANIQAOutput:
        """Оценить `num_crops` случайных 224×224 фрагментов одного RGB.

        Вход H×W×3 uint8, H,W≥224; RGB/255 нормируется как (x−0.5)/0.5.
        Генератор с заданным seed делает crop-позиции воспроизводимыми.
        Токены ViT имеют форму 1×785×768 для первого фрагмента и
        включают CLS; они не являются пространственными координатами.
        """
        if (rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8
                or min(rgb.shape[:2]) < 224 or num_crops < 1):
            raise ValueError("Ожидается RGB uint8 H×W×3, H,W>=224 и num_crops>=1")
        import torch

        rng = np.random.default_rng(seed)
        scores: list[float] = []
        token_output: list[np.ndarray] = []
        def capture(_module, _inputs, output) -> None:
            """Сохранить токены первого crop после девятого блока ViT."""
            if not token_output:
                token_output.append(output.detach().cpu().numpy().copy())
        handle = self.model.vit.blocks[9].register_forward_hook(capture)
        try:
            for _ in range(num_crops):
                top = int(rng.integers(0, rgb.shape[0] - 223))
                left = int(rng.integers(0, rgb.shape[1] - 223))
                patch = rgb[top:top + 224, left:left + 224]
                tensor = torch.from_numpy(np.ascontiguousarray(patch)).permute(2, 0, 1)
                tensor = (tensor.float() / 255. - .5) / .5
                with torch.inference_mode():
                    scores.append(float(self.model(tensor.unsqueeze(0))[0]))
        finally:
            handle.remove()
        values = np.asarray(scores, dtype=np.float32)
        return MANIQAOutput(float(values.mean()), values, token_output[0])
