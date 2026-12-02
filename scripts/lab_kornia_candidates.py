#!/usr/bin/env python3
"""Независимо проверить LoFTR Indoor и DISK Depth на заданных RGB-кадрах."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import kornia
import numpy as np
import torch

from uirs.models.kornia_features import extract_disk, match_loftr
from uirs.research.lab import hash_file, write_json


def load_rgb(row: dict) -> np.ndarray:
    path = Path(row["rgb"])
    if hash_file(path) != row["sha256"]:
        raise ValueError("RGB integrity failed: " + row["id"])
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError("Cannot decode RGB: " + row["id"])
    return cv2.cvtColor(cv2.resize(image, (320, 240)), cv2.COLOR_BGR2RGB)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--first", required=True)
    parser.add_argument("--second", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = {r["id"]: r for r in json.loads(args.rgb.read_text())}
    first, second = load_rgb(rows[args.first]), load_rgb(rows[args.second])
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    match = match_loftr(first, second)
    loftr_seconds = time.monotonic() - start
    np.savez_compressed(args.output / "loftr-matches.npz",
                        points0=match.points0, points1=match.points1,
                        confidence=match.confidence)
    start = time.monotonic()
    features = extract_disk(first, max_features=512)
    disk_seconds = time.monotonic() - start
    write_json(args.output / "result.json", {
        "first": args.first, "second": args.second, "image_size": [320, 240],
        "rgb_only": True, "kornia": kornia.__version__, "torch": torch.__version__,
        "loftr_indoor": {"matches": len(match.points0), "seconds": loftr_seconds,
                         "mean_confidence": float(match.confidence.mean())},
        "disk_depth": {"features": len(features.keypoints), "dimension": 128,
                       "finite": bool(np.isfinite(features.descriptors).all()),
                       "seconds": disk_seconds},
        "input_manifest_sha256": hash_file(args.rgb),
        "scope": "real-image functional check; no pose accuracy or VPR claim",
    })
    print((args.output / "result.json").read_text())


if __name__ == "__main__":
    main()
