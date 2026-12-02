"""Независимые CPU-адаптеры LoFTR Indoor и DISK Depth из Kornia.

Входы — RGB uint8 размера H×W×3. Координаты выходных ключевых точек
измеряются в пикселях входного изображения; дескрипторы DISK имеют 128
измерений. Веса загружаются только при вызове без явно переданной модели.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch


@dataclass(frozen=True)
class LoftrMatches:
    """Соответствия N×2 в пикселях двух кадров и уверенности N."""

    points0: np.ndarray
    points1: np.ndarray
    confidence: np.ndarray


@dataclass(frozen=True)
class DiskFeatures:
    """Ключевые точки N×2 в пикселях и дескрипторы N×128."""

    keypoints: np.ndarray
    descriptors: np.ndarray


def _validate_rgb(rgb: np.ndarray) -> None:
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB image H×W×3")


def match_loftr(
    first: np.ndarray, second: np.ndarray, *, model: object | None = None,
) -> LoftrMatches:
    """Сопоставить два RGB-кадра LoFTR Indoor без оценки позы.

    Подаём модели grayscale float32 [1,1,H,W] в диапазоне [0,1].
    Модель должна быть в режиме eval; при None создаётся версия Indoor.
    """
    _validate_rgb(first)
    _validate_rgb(second)
    if first.shape != second.shape:
        raise ValueError("LoFTR inputs must have equal H×W")
    if model is None:
        import kornia
        model = kornia.feature.LoFTR(pretrained="indoor").eval()
    gray = [torch.from_numpy(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
            .float()[None, None] / 255 for rgb in (first, second)]
    with torch.inference_mode():
        result = model({"image0": gray[0], "image1": gray[1]})
    return LoftrMatches(
        result["keypoints0"].detach().cpu().numpy(),
        result["keypoints1"].detach().cpu().numpy(),
        result["confidence"].detach().cpu().numpy(),
    )


def extract_disk(
    rgb: np.ndarray, *, model: object | None = None, max_features: int = 512,
) -> DiskFeatures:
    """Извлечь признаки DISK Depth из одного RGB-кадра без matching.

    Вход модели — float32 [1,3,H,W] в [0,1]. Лимит N задаётся явно;
    координаты и дескрипторы возвращаются на CPU как NumPy-массивы.
    """
    _validate_rgb(rgb)
    if type(max_features) is not int or max_features <= 0:
        raise ValueError("max_features must be a positive integer")
    if model is None:
        import kornia
        model = kornia.feature.DISK.from_pretrained("depth").eval()
    image = torch.from_numpy(rgb).permute(2, 0, 1).float()[None] / 255
    with torch.inference_mode():
        result = model(image, n=max_features)[0]
    return DiskFeatures(result.keypoints.detach().cpu().numpy(),
                        result.descriptors.detach().cpu().numpy())
