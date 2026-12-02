"""Явный RGB-Workflow реконструкции через конкретные независимые адаптеры.

Проверяются ID, пути и SHA256 кадров. GT и глубина не читаются. PyCOLMAP
получает калибровку K; нейросетевые адаптеры получают явные source/weights.
Выходные позы сохраняют соглашения и масштаб соответствующего метода.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from uirs.methods.multiview import ColmapOptions, reconstruct_pycolmap, validate_reconstruction_inputs
from uirs.methods.neural_multiview import NeuralOptions, reconstruct_mapanything, reconstruct_mast3r
from uirs.research.lab import hash_file


ReconstructionMethod = Literal["pycolmap", "mast3r", "mapanything"]


def validate_rgb_rows(rows: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    """Проверить ID и SHA256; вернуть упорядоченные пути и ID кадров."""
    images = [row["rgb"] for row in rows]
    ids = [row["id"] for row in rows]
    validate_reconstruction_inputs(images, ids)
    for row in rows:
        if hash_file(Path(row["rgb"])) != row["sha256"]:
            raise ValueError("RGB integrity failed: " + row["id"])
    return images, ids


def reconstruct_rgb(
    method: ReconstructionMethod, rows: list[dict[str, Any]], output: Path,
    *, camera: dict[str, Any] | None = None,
    source: Path | None = None, weights: Path | None = None,
    colmap_options: ColmapOptions | None = None,
    neural_options: NeuralOptions | None = None,
) -> dict[str, Any]:
    """Выполнить один метод по упорядоченным RGB-записям в готовый каталог.

    Каждая запись содержит id, rgb, sha256. `camera` требуется только для
    PyCOLMAP. Возвращаются исходные оценки метода; метрический масштаб
    RGB-реконструкции не предполагается. Тяжёлые методы не запускаются вместе.
    """
    images, ids = validate_rgb_rows(rows)
    if not output.is_dir():
        raise ValueError("Output directory must already exist")
    if method == "pycolmap":
        if camera is None:
            raise ValueError("PyCOLMAP requires camera calibration")
        return reconstruct_pycolmap(images, ids, output, camera,
                                    colmap_options or ColmapOptions())
    if method not in ("mast3r", "mapanything"):
        raise ValueError("Unknown reconstruction method")
    if source is None or weights is None:
        raise ValueError("Neural method requires explicit source and weights")
    adapter = reconstruct_mast3r if method == "mast3r" else reconstruct_mapanything
    if neural_options is None:
        return adapter(images, ids, output, source, weights)
    return adapter(images, ids, output, source, weights, neural_options)
