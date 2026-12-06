"""Извлечь глобальный и плотный локальный признак SelaVPR из своего RGB."""

from pathlib import Path
import argparse
import json
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from uirs.models.selavpr_local import load_model, describe


def main() -> None:
    """Проверить локальные файлы или сохранить признаки в сжатом NPZ."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    source = ROOT / ".lab/sources/SelaVPR"
    weight = ROOT / ".lab/downloads/selavpr/selavpr_msls.pth"
    if not args.image.is_file() or not (source / "network.py").is_file() or not weight.is_file():
        parser.error("Изображение, исходники или веса отсутствуют")
    if args.check_only:
        print(json.dumps({"weight_bytes": weight.stat().st_size,
                          "source": str(source), "status": "files_only; inference not run"}, ensure_ascii=False))
        return
    model = load_model(source, weight)
    result = describe(model, np.asarray(Image.open(args.image).convert("RGB")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **result)
    print({name: value.shape for name, value in result.items()})


if __name__ == "__main__":
    main()
