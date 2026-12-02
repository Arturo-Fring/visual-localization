"""Извлечение локальных признаков с конкретными контрактами моделей.

SIFT возвращает OpenCV-точки и дескрипторы, SuperPoint — исходный
словарь LightGlue, XFeat — тензоры N×2 и N×64. Общий базовый класс
для несовместимых выходов здесь не нужен."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np


def extract_sift(gray: np.ndarray, *, max_keypoints: int = 512):
    """Извлечь SIFT из grayscale uint8 H×W; вернуть точки и дескрипторы N×128."""
    import cv2

    if gray.ndim != 2 or gray.dtype != np.uint8 or max_keypoints <= 0:
        raise ValueError("SIFT expects uint8 grayscale H×W and positive budget")
    return cv2.SIFT_create(nfeatures=max_keypoints).detectAndCompute(gray, None)


class SuperPointExtractor:
    """Адаптер закреплённого SuperPoint: путь кадра → исходные признаки LightGlue."""

    def __init__(self, source: Path, *, max_keypoints: int = 512, resize: int = 320):
        if max_keypoints <= 0 or resize <= 0 or not (source / "lightglue").is_dir():
            raise ValueError("Invalid local SuperPoint source or dimensions")
        sys.path.insert(0, str(source))
        from lightglue import SuperPoint
        from lightglue.utils import load_image

        self.model = SuperPoint(max_num_keypoints=max_keypoints, origin="center").eval()
        self.load_image = load_image
        self.resize = resize

    def extract(self, path: Path) -> dict:
        """Вернуть тензоры LightGlue с N точками в пикселях после resize."""
        return self.model.extract(self.load_image(path), resize=self.resize)


class XFeatExtractor:
    """CPU-детектор XFeat для RGB uint8 размера H×W×3."""

    def __init__(self, source: Path, weight: Path, expected_sha256: str,
                 *, max_keypoints: int = 512):
        import torch
        from uirs.research.lab import hash_file

        if max_keypoints <= 0 or hash_file(weight) != expected_sha256:
            raise ValueError("Invalid XFeat budget or checkpoint integrity")
        if torch.cuda.is_available():
            raise RuntimeError("Start this CPU adapter with CUDA_VISIBLE_DEVICES='' before importing torch")
        sys.path.insert(0, str(source))
        from modules.xfeat import XFeat

        torch.set_num_threads(2)
        self.model = XFeat(weights=torch.load(weight, map_location="cpu", weights_only=True),
                           top_k=max_keypoints)

    def extract(self, rgb: np.ndarray) -> dict:
        """Вернуть исходные точки N×2, оценки N и дескрипторы N×64."""
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("XFeat expects uint8 RGB H×W×3")
        return self.model.detectAndCompute(rgb)[0]
