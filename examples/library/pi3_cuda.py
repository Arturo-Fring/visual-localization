"""Одиночный CUDA-запуск Pi3 или Pi3X на одном или двух RGB-кадрах."""

from pathlib import Path
import argparse
import json
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from uirs.models.pi3_local import load_model, predict


def main() -> None:
    """Проверить файлы или сохранить все доступные предсказанные тензоры."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=["pi3", "pi3x"])
    parser.add_argument("output", type=Path)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--pixel-limit", type=int, default=150_000)
    args = parser.parse_args()
    if not 1 <= len(args.images) <= 2 or any(not path.is_file() for path in args.images):
        parser.error("Нужны один или два существующих RGB-файла")
    source = ROOT / ".lab/sources/Pi3"
    weight = ROOT / ".lab/downloads" / args.variant / "model.safetensors"
    if not (source / "pi3/models/pi3.py").is_file() or not weight.is_file():
        parser.error("Локальные исходники или веса отсутствуют")
    if args.check_only:
        print(json.dumps({"variant": args.variant, "weight_bytes": weight.stat().st_size,
                          "source": str(source), "status": "files_only; inference not run"}, ensure_ascii=False))
        return
    model = load_model(source, weight, args.variant)
    images = [np.asarray(Image.open(path).convert("RGB")) for path in args.images]
    result = predict(model, images, pixel_limit=args.pixel_limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **result)
    print({name: value.shape for name, value in result.items()})


if __name__ == "__main__":
    main()
