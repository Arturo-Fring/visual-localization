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


def sift_matches(first: tuple, second: tuple) -> tuple:
    import cv2
    import numpy as np

    keys0, desc0 = first
    keys1, desc1 = second
    if desc0 is None or desc1 is None or len(desc1) < 2:
        return np.empty((0, 2)), np.empty((0, 2))
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    reverse = {m.queryIdx: m.trainIdx for m in matcher.match(desc1, desc0)}
    accepted = []
    for neighbors in matcher.knnMatch(desc0, desc1, k=2):
        if len(neighbors) == 2:
            best, next_best = neighbors
            if (
                best.distance < 0.8 * next_best.distance
                and reverse.get(best.trainIdx) == best.queryIdx
            ):
                accepted.append(best)
    return (
        np.asarray([keys0[m.queryIdx].pt for m in accepted], dtype=float).reshape(
            -1, 2
        ),
        np.asarray([keys1[m.trainIdx].pt for m in accepted], dtype=float).reshape(
            -1, 2
        ),
    )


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
    from lightglue import LightGlue, SuperPoint
    from lightglue.utils import load_image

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
    extractor = SuperPoint(max_num_keypoints=512, origin="center").eval()
    matcher = LightGlue(features="superpoint", flash=False).eval()
    detector = cv2.SIFT_create(nfeatures=512)
    sift_features = {}
    learned_features = {}
    extraction = {}
    with torch.inference_mode():
        for i, path in images.items():
            start = time.monotonic()
            sift_features[i] = detector.detectAndCompute(
                cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), None
            )
            sift_time = time.monotonic() - start
            start = time.monotonic()
            learned_features[i] = extractor.extract(load_image(path), resize=320)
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
                    prediction = matcher(
                        {"image0": learned_features[a], "image1": learned_features[b]}
                    )
                    indices = prediction["matches"][0].cpu().numpy()
                    points0 = (
                        learned_features[a]["keypoints"][0].cpu().numpy()[indices[:, 0]]
                    )
                    points1 = (
                        learned_features[b]["keypoints"][0].cpu().numpy()[indices[:, 1]]
                    )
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
