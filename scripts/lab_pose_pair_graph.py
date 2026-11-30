#!/usr/bin/env python3
"""Build a calibrated RGB-only pose-edge graph for a declared image-pair list.

The pair list is an experimental sampling design, never a traversability map.
Depth and ground-truth poses are absent from this workflow.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from uirs.methods.feature_matching import sift_ratio_mutual
from uirs.methods.poselib_pose import estimate_relative_pose
from uirs.research.lab import hash_file, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--camera", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads(args.rgb.read_text())
    images = {row["id"]: row for row in rows}
    pairs = json.loads(args.pairs.read_text())
    camera = json.loads(args.camera.read_text())
    k = np.asarray(camera["K"], dtype=float).reshape(3, 3)
    sift = cv2.SIFT_create(nfeatures=4096)
    features = {}
    for ident, row in images.items():
        if hash_file(Path(row["rgb"])) != row["sha256"]:
            raise ValueError("RGB integrity failed: " + ident)
        gray = cv2.imread(row["rgb"], cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError("RGB decode failed: " + ident)
        features[ident] = sift.detectAndCompute(gray, None)
    edges = []
    for first, second in pairs:
        if first not in images or second not in images or first == second:
            raise ValueError("Pair references unknown or repeated image")
        p0, p1 = sift_ratio_mutual(features[first], features[second])
        if len(p0) < 8:
            edges.append({"source": first, "target": second,
                          "status": "insufficient_matches", "matches": len(p0)})
            continue
        result = estimate_relative_pose(p0, p1, k, camera["width"], camera["height"])
        edges.append({"source": first, "target": second, "matches": len(p0), **result})
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "pose-edge-graph.json", {
        "schema_version": 1,
        "nodes": [{"id": row["id"], "rgb": row["rgb"]} for row in rows],
        "edges": edges,
        "method": "SIFT ratio+mutual → PoseLib calibrated relative pose",
        "rgb_only": True,
        "translation_scale": "unknown for each edge",
        "physical_traversability": "not inferred",
        "input_sha256": {name: hash_file(path) for name, path in
                         (("rgb", args.rgb), ("camera", args.camera), ("pairs", args.pairs))},
    })
    print(json.dumps({"nodes": len(rows), "pairs": len(pairs),
                      "estimated": sum(e["status"] == "estimated" for e in edges)}))


if __name__ == "__main__":
    main()
