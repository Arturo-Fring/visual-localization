"""Самостоятельный запуск Metric3D V2 Small ONNX на локальном RGB."""

from __future__ import annotations

import argparse
from pathlib import Path
import resource
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from uirs.models.metric3d_onnx import Metric3DOnnx


def main() -> None:
    """Сохранить глубину, нормали и confidence без смешивания с Ground Truth."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Входной RGB-файл")
    parser.add_argument("output", type=Path, help="Выходной NPZ-файл")
    parser.add_argument("--model", type=Path, default=Path(".lab/downloads/metric3d-v2-small-onnx/onnx/model_fp16.onnx"))
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_AS, (3 * 1024**3, 3 * 1024**3))
    rgb = np.asarray(Image.open(args.image).convert("RGB"))
    result = Metric3DOnnx(args.model).predict(rgb)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **result)
    print({name: value.shape for name, value in result.items()})


if __name__ == "__main__":
    main()
