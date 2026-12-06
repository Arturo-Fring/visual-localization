"""Ограниченный CPU inference DA3 Small на одном или двух RGB-файлах."""

from pathlib import Path
import argparse
import resource
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from uirs.models.depth_anything_3 import DepthAnything3Small
from uirs.research.resources import require_memory_headroom


def main() -> None:
    """Сохранить глубину, камеры, confidence и доступные дополнительные массивы."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--resolution", type=int, default=224)
    args = parser.parse_args()
    if len(args.images) > 2:
        parser.error("Первый пилот ограничен двумя кадрами")
    require_memory_headroom(min_available_gib=4.0, min_swap_free_gib=1.0)
    resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))
    images = [np.asarray(Image.open(path).convert("RGB")) for path in args.images]
    model = DepthAnything3Small(ROOT / ".lab/sources/depth-anything-3",
                                 ROOT / ".lab/downloads/depth-anything-3-small")
    result = model.predict(images, process_res=args.resolution)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **result)
    print({name: value.shape for name, value in result.items()})


if __name__ == "__main__":
    main()
