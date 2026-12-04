"""Получить глобальный BoQ-дескриптор собственного RGB-файла."""

from pathlib import Path
import argparse
import resource
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from uirs.models.boq_resnet50 import BoQResNet50


def main() -> None:
    """Сохранить один дескриптор в NPY для сравнения изображений."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_AS, (3 * 1024**3, 3 * 1024**3))
    model = BoQResNet50(ROOT / ".lab/sources/Bag-of-Queries",
                         ROOT / ".lab/downloads/boq-resnet50/resnet50_16384.pth")
    descriptor = model.describe(np.asarray(Image.open(args.image).convert("RGB")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, descriptor)
    print({"shape": descriptor.shape, "norm": float(np.linalg.norm(descriptor))})


if __name__ == "__main__":
    main()
