#!/usr/bin/env python3
"""Оценить CPU Depth Anything V2 Small на восьми сохранённых кадрах."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch

from uirs.datasets.rgb_images import RgbObservation
from uirs.models.depth_anything import DepthAnythingV2Small
from uirs.research.lab import hash_file, write_json


def rank_correlation(first: np.ndarray, second: np.ndarray) -> float:
    """Вернуть корреляцию Пирсона рангов двух одномерных выборок.

    Для непрерывных измерений это Spearman ρ. Ранги вычисляются независимо;
    редкие равные значения разрешаются порядком индексов, что оговорено
    для квантованной GT-глубины.
    """
    if first.shape != second.shape or first.ndim != 1 or len(first) < 2:
        raise ValueError("Expected aligned nonempty vectors")
    ranks = []
    for values in (first, second):
        order = np.argsort(values, kind="stable")
        rank = np.empty(len(values), dtype=float)
        rank[order] = np.arange(len(values))
        ranks.append(rank)
    return float(np.corrcoef(*ranks)[0, 1])


def main() -> None:
    """Загрузить модель один раз, отдельно сохранить prediction и GT-оценку."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    weight = ROOT / ".lab/weights/715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378.pth"
    source = ROOT / ".lab/sources/Depth-Anything-V2"
    source_commit = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    start = time.monotonic()
    model = DepthAnythingV2Small(source, weight,
                                 "715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378")
    load_seconds = time.monotonic() - start
    rows = json.loads(args.rgb.read_text())
    if len(rows) != 32:
        raise ValueError("Expected 32 dense survey observations")
    # По одной позиции в каждой колонке на каждой из двух высот съёмки.
    chosen = [rows[index] for index in (0, 5, 10, 15, 16, 21, 26, 31)]
    args.output.mkdir(parents=True, exist_ok=True)
    predictions = []
    relative_by_id = {}
    for row in chosen:
        rgb = RgbObservation.from_mapping(row).load()
        start = time.monotonic()
        relative = model.predict(rgb)
        relative_by_id[row["id"]] = relative
        predictions.append({"id": row["id"], "seconds": time.monotonic() - start,
                            "shape": list(relative.shape),
                            "range": [float(relative.min()), float(relative.max())]})
        if row == chosen[0] or row == chosen[-1]:
            low, high = np.percentile(relative, [2, 98])
            preview = np.uint8(np.clip((relative - low) / max(high - low, 1e-8), 0, 1) * 255)
            cv2.imwrite(str(args.output / (row["id"] + "-relative-depth.png")), preview)
    write_json(args.output / "predictions-no-GT.json", {
        "model": "Depth Anything V2 Small relative", "device": "CPU",
        "source_commit": source_commit,
        "weight_sha256": hash_file(weight), "rgb_manifest_sha256": hash_file(args.rgb),
        "load_seconds": load_seconds, "predictions": predictions,
    })
    # GT открывается только после фиксации всех RGB-предсказаний на диске.
    rng = np.random.default_rng(42)
    evaluation = []
    for row in chosen:
        relative = relative_by_id[row["id"]]
        metric = np.load(Path(row["rgb"]).with_name("depth_m.npy"), allow_pickle=False)
        valid = np.flatnonzero(np.isfinite(metric.ravel()) & (metric.ravel() > 0.1)
                               & (metric.ravel() < 8))
        indices = rng.choice(valid, size=min(5000, len(valid)), replace=False)
        score = rank_correlation(relative.ravel()[indices], metric.ravel()[indices])
        evaluation.append({"id": row["id"], "sampled_valid_pixels": len(indices),
                           "spearman_relative_vs_metric_depth": score,
                           "spearman_relative_vs_inverse_depth": -score})
    write_json(args.output / "evaluation.json", {
        "rows": evaluation, "median_inverse_depth_spearman": float(np.median(
            [row["spearman_relative_vs_inverse_depth"] for row in evaluation])),
        "peak_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "torch": torch.__version__, "opencv": cv2.__version__,
        "protocol": "GT loaded only after predictions-no-GT.json; fixed 5000 sampled valid pixels per frame, seed 42.",
        "limitation": "Relative model output has no metric scale; rank correlation alone does not establish accuracy near depth discontinuities or usefulness for PnP.",
    })
    print(json.dumps({"frames": len(chosen), "median_inverse_depth_spearman":
                      float(np.median([row["spearman_relative_vs_inverse_depth"]
                                       for row in evaluation]))}))


if __name__ == "__main__":
    main()
