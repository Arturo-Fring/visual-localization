#!/usr/bin/env python3
"""Загрузить два RGB-наблюдения, сопоставить SIFT и оценить позу PoseLib."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from uirs.datasets.rgb_images import RgbObservation
from uirs.methods.feature_matching import sift_ratio_mutual
from uirs.methods.local_features import extract_sift
from uirs.methods.poselib_pose import estimate_relative_pose


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb", type=Path, default=ROOT / "configs/scenarios/house-camera-dense-geometry-rgb.json")
    parser.add_argument("--camera", type=Path, required=True)
    parser.add_argument("--first", default="grid_h0_r0_c0")
    parser.add_argument("--second", default="grid_h0_r0_c1")
    args = parser.parse_args()
    rows = {row["id"]: row for row in json.loads(args.rgb.read_text())}
    images = [RgbObservation.from_mapping(rows[ident]).load()
              for ident in (args.first, args.second)]
    features = [extract_sift(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), max_keypoints=4096)
                for image in images]
    points0, points1 = sift_ratio_mutual(features[0], features[1])
    calibration = json.loads(args.camera.read_text())
    k = np.asarray(calibration["K"], dtype=float).reshape(3, 3)
    result = estimate_relative_pose(points0, points1, k,
                                    calibration["width"], calibration["height"])
    print("Соответствий:", len(points0), "инлайеров:", result.get("inliers", 0))
    print("Статус:", result["status"], "масштаб переноса:", result.get("translation_scale", "не оценён"))
    if result["status"] == "estimated":
        print("T_second_first:", np.asarray(result["T_second_first"]))


if __name__ == "__main__":
    main()
