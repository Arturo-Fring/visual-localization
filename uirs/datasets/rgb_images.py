"""RGB-наблюдение с проверкой SHA256 до декодирования изображения."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np

from uirs.research.lab import hash_file


@dataclass(frozen=True)
class RgbObservation:
    """ID, путь и хеш RGB-файла; GT и глубина сюда не входят."""

    id: str
    path: Path
    sha256: str

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> "RgbObservation":
        """Прочитать `sha256` съёмки или `rgb_sha256` слоя карты."""
        ident = row.get("id")
        path = row.get("rgb")
        checksum = row.get("rgb_sha256", row.get("sha256"))
        if (not isinstance(ident, str) or not ident
                or not isinstance(path, str) or not path
                or not isinstance(checksum, str) or len(checksum) != 64):
            raise ValueError("RGB observation needs ID, path and SHA256")
        return cls(ident, Path(path), checksum)

    def load(self, *, resize: tuple[int, int] | None = None) -> np.ndarray:
        """Вернуть RGB uint8 размера H×W×3; resize задаётся как (width,height)."""
        if hash_file(self.path) != self.sha256:
            raise ValueError("RGB integrity failed: " + self.id)
        image = cv2.imread(str(self.path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("RGB decode failed: " + self.id)
        if resize is not None:
            width, height = resize
            if width <= 0 or height <= 0:
                raise ValueError("RGB resize dimensions must be positive")
            image = cv2.resize(image, (width, height))
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
