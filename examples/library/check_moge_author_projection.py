"""Сверить восстановленную MoGe-2 геометрию с исходными PyTorch-функциями."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from uirs.geometry.moge_postprocess import postprocess
from uirs.research.resources import require_memory_headroom


def run() -> dict:
    """Сравнить f, shift, K, Z и XYZ на одинаковых raw тензорах."""
    require_memory_headroom(min_available_gib=4.0, min_swap_free_gib=1.0)
    import torch
    import utils3d_moge as utils3d
    from moge.utils.geometry_torch import recover_focal_shift

    comparisons = []
    for path in sorted((ROOT / ".lab/results/moge2-onnx-cpu-2026-12-04").glob("*.npz")):
        with np.load(path, allow_pickle=False) as raw:
            points = raw["points"][0]
            mask = raw["mask"][0] > .5
            scale = float(raw["metric_scale"][0])
        own = postprocess(points, mask, scale)
        height, width = mask.shape
        focal, shift = recover_focal_shift(torch.from_numpy(points)[None],
                                           torch.from_numpy(mask)[None])
        aspect = width / height
        fx = focal / 2 * np.hypot(1, aspect) / aspect
        fy = focal / 2 * np.hypot(1, aspect)
        intrinsics = utils3d.pt.intrinsics_from_focal_center(
            fx, fy, torch.tensor(.5), torch.tensor(.5))
        depth = (torch.from_numpy(points[..., 2])[None] + shift[:, None, None]) * scale
        projected = utils3d.pt.depth_map_to_point_map(depth, intrinsics)
        valid = own.valid
        normalized_own_k = own.K.copy()
        normalized_own_k[0] /= width
        normalized_own_k[1] /= height
        comparisons.append({
            "view_id": path.stem,
            "abs_focal_difference": abs(own.focal_diagonal - float(focal[0])),
            "abs_shift_difference": abs(own.shift - float(shift[0])),
            "max_intrinsics_difference": float(np.max(np.abs(
                normalized_own_k - intrinsics[0].numpy()))),
            "max_depth_difference_m": float(np.max(np.abs(
                own.depth_m[valid] - depth[0].numpy()[valid]))),
            "max_point_difference_m": float(np.max(np.abs(
                own.points_m[valid] - projected[0].numpy()[valid]))),
        })
    report = {"source_commit": "74fbce054ebed49800de42d0ad0e83495065719a",
              "comparisons": comparisons,
              "scope": "Официальные функции focal/shift и utils3d-перепроекции; raw forward ONNX не сравнивался с PyTorch."}
    target = ROOT / "docs/lab_evidence/2026-12-04/moge2-onnx/author-projection-parity.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
