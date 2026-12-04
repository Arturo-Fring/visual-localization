"""CPU-вызов официального MoGe-2 ViT-S Normal ONNX без скрытого postprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class MogeRawPrediction:
    """Сырые выходы модели: pointmap, normal, mask и scale.

    `points` — аффинный pointmap в оптической системе, не готовая
    метрическая карта. `normal` в координатах камеры; `mask` — непрерывный
    score. Для воспроизведения `infer()` автора необходимы восстановление
    focal/shift и перепроекция, не входящие в официальный ONNX-граф.
    """

    points: np.ndarray
    normal: np.ndarray
    mask: np.ndarray
    metric_scale: np.ndarray


def load_cpu_model(path: Path, threads: int = 1):
    """Загрузить один ONNX-граф с ограниченным числом CPU-потоков.

    Сессия должна переиспользоваться для нескольких кадров. Импорт ORT
    выполняется только при вызове, чтобы не расходовать RAM при импорте
    остальной библиотеки.
    """
    if threads < 1 or not path.is_file():
        raise ValueError("Missing ONNX model or invalid thread count")
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    return ort.InferenceSession(str(path), sess_options=options,
                                providers=["CPUExecutionProvider"])


def infer_raw(session, image_chw: np.ndarray, num_tokens: int = 256) -> MogeRawPrediction:
    """Запустить raw forward на RGB тензоре 1×3×H×W в диапазоне [0,1].

    `num_tokens` задаёт вычислительный бюджет; меньшие значения быстрее,
    но не эквивалентны настройке автора 1800. Размерность выходов берётся
    из графа, не предполагается равной исходному разрешению.
    """
    image = np.asarray(image_chw, dtype=np.float32)
    if (image.ndim != 4 or image.shape[:2] != (1, 3)
            or not np.isfinite(image).all() or image.min() < 0 or image.max() > 1
            or num_tokens < 1):
        raise ValueError("Expected finite RGB 1×3×H×W in [0,1]")
    inputs = session.get_inputs()
    if [item.name for item in inputs] != ["image", "num_tokens"]:
        raise ValueError("Unexpected official MoGe ONNX input contract")
    names = [item.name for item in session.get_outputs()]
    if names not in (["points", "normal", "mask", "metric_scale"],
                     ["points", "normal", "mask", "scale"]):
        raise ValueError("Unexpected official MoGe ONNX output contract")
    outputs = session.run(names, {"image": image,
                                  "num_tokens": np.asarray(num_tokens, dtype=np.int64)})
    if not all(np.isfinite(value).all() for value in outputs):
        raise ValueError("MoGe returned nonfinite values")
    return MogeRawPrediction(*outputs)
