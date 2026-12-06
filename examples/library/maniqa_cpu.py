"""Оценить собственные RGB через MANIQA Koniq10k на CPU и сохранить токены.

Пример: OMP_NUM_THREADS=1 PYTHONPATH=. .lab/envs/maniqa-cpu/bin/python \
  examples/library/maniqa_cpu.py --output /tmp/maniqa first.png second.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
from PIL import Image

from uirs.models.maniqa_local import MANIQALocal
from uirs.research.resources import require_memory_headroom


def run(images: list[Path], output: Path, num_crops: int = 5,
        source: Path = Path(".lab/sources/MANIQA"),
        checkpoint: Path = Path(".lab/downloads/maniqa-koniq10k/ckpt_koniq10k.pt"),
        derived: Path = Path(".lab/derived/MANIQA-CPU")) -> dict:
    """Загрузить модель один раз и сохранить покадровые оценки и ViT-токены."""
    if not images:
        raise ValueError("Нужен хотя бы один RGB-файл")
    require_memory_headroom(min_available_gib=5.0, min_swap_free_gib=1.0)
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    model = MANIQALocal(source, checkpoint, derived)
    load_seconds = perf_counter() - started
    rows = []
    for index, path in enumerate(images):
        rgb = np.asarray(Image.open(path).convert("RGB"))
        started = perf_counter()
        result = model.predict(rgb, num_crops=num_crops, seed=20)
        elapsed = perf_counter() - started
        tokens_path = output / f"tokens-{index:04d}.npz"
        np.savez_compressed(tokens_path, vit_tokens=result.vit_tokens.astype(np.float16))
        rows.append({"image": str(path), "score": result.score,
                     "crop_scores": result.crop_scores.tolist(),
                     "tokens": str(tokens_path), "seconds": elapsed})
        print(f"MANIQA {index + 1}/{len(images)}: {path.name} {result.score:.4f}",
              file=sys.stderr, flush=True)
    report = {"model": "MANIQA Koniq10k", "num_crops": num_crops,
              "load_seconds": load_seconds,
              "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "images": rows}
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def main() -> None:
    """Прочитать произвольные RGB-файлы и пути из аргументов командной строки."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-crops", type=int, default=5)
    parser.add_argument("--source", type=Path, default=Path(".lab/sources/MANIQA"))
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(".lab/downloads/maniqa-koniq10k/ckpt_koniq10k.pt"))
    args = parser.parse_args()
    print(json.dumps(run(args.images, args.output, args.num_crops,
                         args.source, args.checkpoint), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
