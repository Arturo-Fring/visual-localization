"""Компактные кодеки глобальных дескрипторов с reference-only обучением."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import numpy as np

CodecKind = Literal["fp32", "fp16", "int8", "pca32", "pca64", "pca128"]


@dataclass(frozen=True)
class DescriptorCodec:
    """Параметры кодирования D-мерных дескрипторов и матрица K×D PCA."""

    kind: CodecKind
    mean: np.ndarray | None = None
    components: np.ndarray | None = None
    scales: np.ndarray | None = None

    def encode(self, vectors: np.ndarray) -> np.ndarray:
        """Закодировать N×D в FP32, FP16, INT8 либо PCA-пространство N×K.

        Для INT8 масштабы s_j=max_i |x_ij|/127 получены только по
        reference; квантование q=clip(round(x/s),−127,127). PCA использует
        центрирование по reference и правые сингулярные векторы.
        """
        x = np.asarray(vectors, dtype=np.float32)
        if x.ndim != 2 or not np.isfinite(x).all():
            raise ValueError("Ожидается конечная матрица N×D")
        if self.components is not None:
            if x.shape[1] != len(self.mean):
                raise ValueError("Размерность входа не совпала с PCA")
            x = (x - self.mean) @ self.components.T
            x = _unit_rows(x)
        if self.scales is not None:
            if x.shape[1] != len(self.scales):
                raise ValueError("Размерность не совпала с INT8 scale")
            return np.clip(np.rint(x / self.scales), -127, 127).astype(np.int8)
        return x.astype(np.float32 if self.kind == "fp32" else np.float16)

    def decoded_unit(self, encoded: np.ndarray) -> np.ndarray:
        """Восстановить единичные FP32-векторы для cosine-поиска."""
        x = encoded.astype(np.float32)
        if self.scales is not None:
            x *= self.scales
        return _unit_rows(x)


def _unit_rows(vectors: np.ndarray) -> np.ndarray:
    """Нормировать строки, оставляя нулевой вектор нулевым."""
    norm = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norm, 1e-12)


def fit_codec(reference: np.ndarray, kind: CodecKind) -> DescriptorCodec:
    """Оценить параметры только по N×D reference, не читая validation/query.

    Центрированная PCA имеет ранг ≤N−1; запрошенные K должны быть меньше N.
    Ортонормированный базис SVD не имеет единиц и не восстанавливает
    исходные метры/позы — это преобразование дескрипторного пространства.
    """
    x = np.asarray(reference, dtype=np.float32)
    if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Нужна конечная reference-матрица с ≥2 строками")
    if kind in ("fp32", "fp16"):
        return DescriptorCodec(kind)
    if kind == "int8":
        scales = np.maximum(np.max(np.abs(x), axis=0) / 127, 1e-8)
        return DescriptorCodec(kind, scales=scales.astype(np.float32))
    if kind.startswith("pca"):
        count = int(kind[3:])
        if count >= len(x) or count > x.shape[1]:
            raise ValueError("PCA-ранг ограничен числом reference−1 и размерностью")
        mean = x.mean(axis=0)
        _, _, vt = np.linalg.svd(x - mean, full_matrices=False)
        return DescriptorCodec(kind, mean=mean.astype(np.float32),
                               components=vt[:count].astype(np.float32))
    raise ValueError(f"Неизвестный кодек: {kind}")
