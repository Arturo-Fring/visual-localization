"""CPU-адаптер Metric3D V2 Small ONNX с явно ограниченной предобработкой."""

from __future__ import annotations

from pathlib import Path

import numpy as np


class Metric3DOnnx:
    """Загрузить один сеанс ONNX Runtime и повторно применять его к RGB-кадрам."""

    def __init__(self, model_path: Path):
        """Проверить локальный файл весов и создать CPU-сеанс с одним потоком."""
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        self.session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )

    def predict(self, rgb: np.ndarray) -> dict[str, np.ndarray]:
        """Вернуть depth H×W, normals H×W×3 и confidence H×W для RGB uint8.

        Вход приводится к 224×224 и [0, 1] с каналами RGB. Это повторяет
        прежний функциональный forward, но не подтверждает авторскую
        калибровку, геометрию исходного кадра или метрический масштаб.
        """
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("Ожидается изображение RGB uint8 H×W×3")
        from PIL import Image

        resized = np.asarray(Image.fromarray(rgb).resize((224, 224)))
        tensor = np.transpose(resized.astype(np.float16) / np.float16(255), (2, 0, 1))[None]
        depth, normals, confidence = self.session.run(None, {"pixel_values": tensor})
        return {
            "depth": depth[0].astype(np.float32),
            "normals": np.transpose(normals[0].astype(np.float32), (1, 2, 0)),
            "confidence": confidence[0].astype(np.float32),
        }
