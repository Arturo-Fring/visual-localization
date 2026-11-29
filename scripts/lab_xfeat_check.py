#!/usr/bin/env python3
"""Verify the pinned XFeat candidate on actual held-out scene images, CPU only."""

from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import os

os.environ["CUDA_VISIBLE_DEVICES"] = (
    ""  # Upstream auto-selects CUDA; this adapter is deliberately CPU-only.
)
import cv2
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uirs.research.lab import hash_file, write_json


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rgb", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    registry = json.loads((ROOT / ".lab/xfeat-assets.json").read_text())
    if hash_file(Path(registry["weight"])) != registry["sha256"]:
        raise ValueError("Weight integrity failed")
    sys.path.insert(0, str(ROOT / ".lab/sources/XFeat"))
    from modules.xfeat import XFeat

    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = XFeat(
        weights=torch.load(registry["weight"], map_location="cpu", weights_only=True),
        top_k=512,
    )
    rows = json.loads(a.rgb.read_text())
    results = []
    start = time.monotonic()
    for row in rows[:6]:
        if hash_file(Path(row["rgb"])) != row["sha256"]:
            raise ValueError("RGB integrity failed")
        image = cv2.cvtColor(cv2.imread(row["rgb"]), cv2.COLOR_BGR2RGB)
        features = model.detectAndCompute(image)[0]
        assert torch.isfinite(features["descriptors"]).all()
        results.append(
            {
                "id": row["id"],
                "keypoints": len(features["keypoints"]),
                "descriptor_dimension": features["descriptors"].shape[1],
            }
        )
    write_json(
        a.output / "result.json",
        {
            "tool": "XFeat",
            "status": "smoke_passed",
            "device": str(model.dev),
            "seconds": time.monotonic() - start,
            "images": results,
            "assets": registry,
            "scope": "feature extraction, not localization benchmark",
        },
    )


if __name__ == "__main__":
    main()
