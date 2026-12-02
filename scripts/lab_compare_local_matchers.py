#!/usr/bin/env python3
"""CPU-сравнение SIFT, DISK, XFeat и LoFTR на одинаковых парах Small House."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import resource
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import kornia
import numpy as np
import torch

from uirs.datasets.rgb_images import RgbObservation
from uirs.methods.feature_matching import match_float_descriptors, sift_ratio_mutual
from uirs.methods.local_features import XFeatExtractor
from uirs.methods.opencv_pose import estimate_cv_pose
from uirs.models.kornia_features import extract_disk, match_loftr
from uirs.research.lab import hash_file, write_json
from uirs.research.rgbd import relative_transform, pose_errors


def evaluate(estimates: list[dict], evaluation_dir: Path) -> None:
    """Добавить ошибки после завершения RGB-оценок; GT только для оценки."""
    poses = {}
    for row in estimates:
        if row["status"] != "estimated":
            continue
        for ident in (row["first"], row["second"]):
            if ident not in poses:
                truth = json.loads((evaluation_dir / (ident + ".json")).read_text())
                poses[ident] = np.asarray(truth["T_world_optical"])
        actual = relative_transform(poses[row["first"]], poses[row["second"]])
        predicted = np.asarray(row["T_second_first"])
        row["rotation_error_deg"] = pose_errors(predicted, actual)["rotation_error_deg"]
        a, b = predicted[:3, 3], actual[:3, 3]
        row["direction_error_deg"] = float(np.degrees(np.arccos(np.clip(
            np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))


def main() -> None:
    """Загрузить модели единожды, сопоставить общие пары и сохранить оценки."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pair-limit", type=int, default=16)
    args = parser.parse_args()
    if args.pair_limit <= 0:
        raise ValueError("pair-limit must be positive")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    cv2.setRNGSeed(42)
    rows = json.loads(args.rgb.read_text())
    all_pairs = json.loads(args.pairs.read_text())
    indices = np.linspace(0, len(all_pairs) - 1,
                          min(args.pair_limit, len(all_pairs)), dtype=int)
    pairs = [all_pairs[index] for index in indices]
    selected_ids = {name for pair in pairs for name in pair}
    images = {row["id"]: RgbObservation.from_mapping(row).load(resize=(320, 240))
              for row in rows if row["id"] in selected_ids}
    camera = json.loads((args.capture / "camera.json").read_text())
    if (camera["width"], camera["height"]) != (400, 300):
        raise ValueError("Expected original 400×300 calibration")
    k = np.asarray(camera["K"], float).reshape(3, 3)
    k[0] *= 320 / camera["width"]
    k[1] *= 240 / camera["height"]
    assets = json.loads((ROOT / ".lab/xfeat-assets.json").read_text())
    xfeat = XFeatExtractor(ROOT / ".lab/sources/XFeat", Path(assets["weight"]),
                           assets["sha256"], max_keypoints=512)
    disk = kornia.feature.DISK.from_pretrained("depth").eval()
    loftr = kornia.feature.LoFTR(pretrained="indoor").eval()
    sift = cv2.SIFT_create(nfeatures=512)
    extractors = {
        "SIFT": lambda image: sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), None),
        "DISK Depth": lambda image: extract_disk(image, model=disk, max_features=512),
        "XFeat": xfeat.extract,
    }
    results = []
    for method, extractor in extractors.items():
        start = time.monotonic()
        features = {name: extractor(image) for name, image in images.items()}
        extraction_seconds = time.monotonic() - start
        for first, second in pairs:
            start = time.monotonic()
            a, b = features[first], features[second]
            if method == "SIFT":
                points0, points1 = sift_ratio_mutual(a, b)
            elif method == "DISK Depth":
                points0, points1 = match_float_descriptors(
                    a.keypoints, a.descriptors, b.keypoints, b.descriptors)
            else:
                points0, points1 = match_float_descriptors(
                    a["keypoints"].cpu().numpy(), a["descriptors"].cpu().numpy(),
                    b["keypoints"].cpu().numpy(), b["descriptors"].cpu().numpy())
            match_seconds = time.monotonic() - start
            start = time.monotonic()
            pose = estimate_cv_pose(points0, points1, k, 320, 240)
            results.append({"method": method, "first": first, "second": second,
                            "matches": len(points0), "extraction_seconds_total": extraction_seconds,
                            "matching_seconds": match_seconds,
                            "pose_seconds": time.monotonic() - start, **pose})
    for first, second in pairs:
        start = time.monotonic()
        match = match_loftr(images[first], images[second], model=loftr)
        match_seconds = time.monotonic() - start
        start = time.monotonic()
        pose = estimate_cv_pose(match.points0, match.points1, k, 320, 240)
        results.append({"method": "LoFTR Indoor", "first": first, "second": second,
                        "matches": len(match.points0), "matching_seconds": match_seconds,
                        "pose_seconds": time.monotonic() - start, **pose})
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "estimates-no-GT.json", results)
    evaluate(results, args.capture / "evaluation")
    summary = []
    for method in ("SIFT", "DISK Depth", "XFeat", "LoFTR Indoor"):
        subset = [row for row in results if row["method"] == method]
        passed = [row for row in subset if row["status"] == "estimated"]
        summary.append({"method": method, "pairs": len(subset), "estimated": len(passed),
                        "median_matches": float(np.median([row["matches"] for row in subset])),
                        "median_inliers": float(np.median([row["inliers"] for row in subset])),
                        "median_rotation_error_deg": float(np.median([row["rotation_error_deg"] for row in passed])) if passed else None,
                        "median_direction_error_deg": float(np.median([row["direction_error_deg"] for row in passed])) if passed else None,
                        "total_matching_seconds": sum(row["matching_seconds"] for row in subset),
                        "extraction_seconds": subset[0].get("extraction_seconds_total", 0),
                        })
    write_json(args.output / "evaluation.json", {
        "schema_version": 1, "summary": summary, "rows": results,
        "peak_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "device": "CPU", "torch": torch.__version__, "kornia": kornia.__version__,
        "opencv": cv2.__version__, "image_size": [320, 240], "K": k.tolist(),
        "seed": 42, "pair_limit": args.pair_limit,
        "pair_indices": indices.tolist(),
        "input_sha256": {"rgb": hash_file(args.rgb), "pairs": hash_file(args.pairs),
                         "camera": hash_file(args.capture / "camera.json")},
        "protocol": "Same ordered pairs and OpenCV essential pose for all matchers; GT loaded only after estimates-no-GT.json is written.",
        "limitations": "Single controlled scene; no hyperparameter tuning or independent session. RSS is process peak, not per-model memory. LoFTR time includes pair inference; other methods report extraction separately.",
    })
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
