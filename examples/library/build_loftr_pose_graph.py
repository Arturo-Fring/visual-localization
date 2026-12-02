#!/usr/bin/env python3
"""Построить RGB-граф LoFTR/OpenCV на трёх кадрах, только CPU.

Запуск: CUDA_VISIBLE_DEVICES='' .lab/envs/local-matching/bin/python
  examples/library/build_loftr_pose_graph.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import kornia

from uirs.methods.opencv_pose import estimate_cv_pose
from uirs.models.kornia_features import match_loftr
from uirs.workflows.pose_pair_graph import build_pose_pair_graph


def main() -> None:
    """Создать модель единожды и передать её в matcher всех пар."""
    rows = json.loads((ROOT / "configs/scenarios/house-camera-dense-geometry-rgb.json").read_text())[:3]
    camera_path = ROOT / ".lab/queue/house-camera-dense-geometry/attempt-1796067457959691478/capture/camera.json"
    camera = json.loads(camera_path.read_text())
    model = kornia.feature.LoFTR(pretrained="indoor").eval()

    def pair_matcher(first, second):
        """Вернуть точки LoFTR в пикселях кадров 320×240."""
        matches = match_loftr(first, second, model=model)
        return matches.points0, matches.points1

    graph = build_pose_pair_graph(
        rows, camera, [[rows[0]["id"], rows[1]["id"]],
                      [rows[1]["id"], rows[2]["id"]]],
        pair_matcher=pair_matcher, matcher_name="LoFTR Indoor",
        estimator=estimate_cv_pose, estimator_name="OpenCV essential RANSAC",
        resize=(320, 240),
    )
    print(json.dumps({"method": graph["method"], "image_size": graph["image_size"],
                      "edges": [{"source": edge["source"], "target": edge["target"],
                                 "status": edge["status"], "matches": edge["matches"],
                                 "inliers": edge.get("inliers")}
                                for edge in graph["edges"]]}, indent=2))


if __name__ == "__main__":
    main()
