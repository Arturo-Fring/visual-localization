#!/usr/bin/env python3
"""Independent SIFT and SuperPoint/LightGlue matching; RGB-only inputs, no GT."""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uirs.research.lab import hash_file, write_json
from uirs.methods.local_features import extract_sift, SuperPointExtractor
from uirs.methods.feature_matching import sift_ratio_mutual, SuperPointLightGlueMatcher


def sift_matches(first: tuple, second: tuple) -> tuple:
    """Compatibility name for historical callers; see reusable matcher."""
    return sift_ratio_mutual(first, second)


def main() -> None:
    import cv2
    import numpy as np
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    cv2.setNumThreads(2)
    os.environ["TORCH_HOME"] = str(ROOT / ".lab/cache/torch")
    registry = json.loads((ROOT / ".lab/lightglue-assets.json").read_text())
    for asset in registry["weights"]:
        if (
            hash_file(Path(asset["path"])) != asset["sha256"]
            or not Path(asset["cache_alias"]).is_file()
        ):
            raise ValueError(
                "Local checkpoint integrity/cache failure; implicit downloads forbidden"
            )
    source = ROOT / ".lab/sources/LightGlue"
    sys.path.insert(0, str(source))

    pairs = json.loads(args.pairs.read_text())["pairs"]
    observations = {
        v["id"]: v for v in json.loads((args.capture / "observations.json").read_text())
    }
    ids = sorted({p[k] for p in pairs for k in ("first", "second")})
    images = {i: args.capture / observations[i]["rgb"] for i in ids}
    write_json(
        args.output / "inputs.json",
        {
            "images": {
                i: {"path": str(p), "sha256": hash_file(p)} for i, p in images.items()
            },
            "pairs_sha256": hash_file(args.pairs),
            "source_commit": registry["source"]["commit"],
            "weights": [
                {"id": w["id"], "sha256": w["sha256"]} for w in registry["weights"]
            ],
            "ground_truth_used": False,
            "depth_used": False,
            "torch": torch.__version__,
            "opencv": cv2.__version__,
            "keypoint_budget": 512,
            "coordinate_convention": "pixel centers at integer coordinates",
        },
    )
    extractor = SuperPointExtractor(source, max_keypoints=512, resize=320)
    matcher = SuperPointLightGlueMatcher(source)
    sift_features = {}
    learned_features = {}
    extraction = {}
    with torch.inference_mode():
        for i, path in images.items():
            start = time.monotonic()
            sift_features[i] = extract_sift(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE))
            sift_time = time.monotonic() - start
            start = time.monotonic()
            learned_features[i] = extractor.extract(path)
            extraction[i] = {
                "sift_s": sift_time,
                "superpoint_s": time.monotonic() - start,
                "sift_count": len(sift_features[i][0]),
                "superpoint_count": learned_features[i]["keypoints"].shape[1],
            }
        results = []
        for pair in pairs:
            a, b = pair["first"], pair["second"]
            for method in ("sift", "superpoint-lightglue"):
                start = time.monotonic()
                if method == "sift":
                    points0, points1 = sift_matches(sift_features[a], sift_features[b])
                else:
                    points0, points1 = matcher.match(learned_features[a], learned_features[b])
                destination = args.output / method / (pair["id"] + ".npz")
                destination.parent.mkdir(exist_ok=True)
                np.savez(destination, points0=points0, points1=points1)
                result = {
                    **pair,
                    "method": method,
                    "matches": len(points0),
                    "matching_seconds": time.monotonic() - start,
                    "file": str(destination.relative_to(args.output)),
                    "sha256": hash_file(destination),
                }
                results.append(result)
                write_json(args.output / "matches.json", results)
                print(method, pair["id"], len(points0), flush=True)
        write_json(args.output / "extraction.json", extraction)


if __name__ == "__main__":
    main()
