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
    gray = [torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)).float()[None, None] / 255
            for im in (first, second)]
    start = time.monotonic()
    loftr = kornia.feature.LoFTR(pretrained="indoor").eval()
    with torch.inference_mode():
        match = loftr({"image0": gray[0], "image1": gray[1]})
    loftr_seconds = time.monotonic() - start
    points0 = match["keypoints0"].cpu().numpy()
    points1 = match["keypoints1"].cpu().numpy()
    np.savez_compressed(args.output / "loftr-matches.npz",
                        points0=points0, points1=points1,
                        confidence=match["confidence"].cpu().numpy())
    del loftr
    start = time.monotonic()
    disk = kornia.feature.DISK.from_pretrained("depth").eval()
    color = torch.from_numpy(first).permute(2, 0, 1).float()[None] / 255
    with torch.inference_mode():
        features = disk(color, n=512)[0]
    disk_seconds = time.monotonic() - start
    write_json(args.output / "result.json", {
        "first": args.first, "second": args.second, "image_size": [320, 240],
        "rgb_only": True, "kornia": kornia.__version__, "torch": torch.__version__,
        "loftr_indoor": {"matches": len(points0), "seconds": loftr_seconds,
                         "mean_confidence": float(match["confidence"].mean())},
        "disk_depth": {"features": len(features.keypoints), "dimension": 128,
                       "finite": bool(torch.isfinite(features.descriptors).all()),
                       "seconds": disk_seconds},
        "input_manifest_sha256": hash_file(args.rgb),
        "scope": "real-image functional check; no pose accuracy or VPR claim",
    })
    print((args.output / "result.json").read_text())


if __name__ == "__main__":
    main()
