"""Одиночный CUDA-запуск VGGT-1B на одном или двух RGB-кадрах."""

from pathlib import Path
import argparse
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from uirs.models.vggt_local import load_model, predict


def main() -> None:
    """Проверить файлы или сохранить глубину, точки и итерации поз в NPZ."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= len(args.images) <= 2 or any(not path.is_file() for path in args.images):
        parser.error("Нужны один или два существующих RGB-файла")
    source = ROOT / ".lab/sources/VGGT"
    weight = ROOT / ".lab/downloads/vggt-1b/model.pt"
    if not (source / "vggt/models/vggt.py").is_file() or not weight.is_file():
        parser.error("Локальные исходники или веса отсутствуют")
    if args.check_only:
        print(json.dumps({"weight_bytes": weight.stat().st_size,
                          "source": str(source), "status": "files_only; inference not run"}, ensure_ascii=False))
        return
    model = load_model(source, weight)
    result = predict(model, source, args.images)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **result)
    print({name: value.shape for name, value in result.items()})


if __name__ == "__main__":
    main()
