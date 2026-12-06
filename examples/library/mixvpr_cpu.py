"""Запустить MixVPR на своих RGB-файлах и сохранить дескрипторы и карты признаков.

Пример: PYTHONPATH=. .lab/envs/mixvpr-cpu/bin/python examples/library/mixvpr_cpu.py \
  --output /tmp/mixvpr.npz image1.png image2.png
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
from PIL import Image

from uirs.models.mixvpr_local import MixVPRLocal


def run(images: list[Path], output: Path, source: Path, checkpoint: Path) -> dict:
    """Обработать снимки одной моделью и сохранить два массива и метаданные.

    В NPZ форма descriptors: N×512, feature_maps: N×1024×20×20.
    Косинусная близость получается скалярным произведением строк descriptors.
    """
    if not images:
        raise ValueError("Нужен хотя бы один RGB-файл")
    start = time.perf_counter()
    model = MixVPRLocal(source, checkpoint)
    load_s = time.perf_counter() - start
    descriptors: list[np.ndarray] = []
    maps: list[np.ndarray] = []
    image_times: list[float] = []
    for path in images:
        rgb = np.asarray(Image.open(path).convert("RGB"))
        tick = time.perf_counter()
        result = model.infer(rgb)
        image_times.append(time.perf_counter() - tick)
        descriptors.append(result.descriptor)
        maps.append(result.feature_map.astype(np.float16))
    output.parent.mkdir(parents=True, exist_ok=True)
    vectors = np.stack(descriptors)
    np.savez_compressed(output, descriptors=vectors, feature_maps=np.stack(maps),
                        image_paths=np.asarray([str(path) for path in images]))
    similarity = vectors @ vectors.T
    report = {
        "images": [str(path) for path in images],
        "output": str(output),
        "descriptor_shape": list(vectors.shape),
        "feature_map_shape": [len(images), *maps[0].shape],
        "load_seconds": load_s,
        "inference_seconds": image_times,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "off_diagonal_similarity": similarity[np.triu_indices(len(images), 1)].tolist(),
    }
    output.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def main() -> None:
    """Разобрать пути и запустить один CPU-процесс с ограничением потоков снаружи."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=Path(".lab/sources/MixVPR"))
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(".lab/downloads/mixvpr-resnet50-512/model.ckpt"))
    args = parser.parse_args()
    print(json.dumps(run(args.images, args.output, args.source, args.checkpoint),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
