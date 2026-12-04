"""Проверить авторскую постобработку сохранённых MoGe-2 raw-карт на CPU."""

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
    """Оценить метрическую глубину без нового inference или загрузки GPU."""
    require_memory_headroom(min_available_gib=4.0, min_swap_free_gib=1.0)
    capture = ROOT / ".lab/queue/house-camera-dense-geometry/attempt-1796067457959691478/capture"
    rows = {row["id"]: row for row in json.loads((capture / "observations.json").read_text())}
    saved = ROOT / ".lab/results/moge2-onnx-cpu-2026-12-04"
    output = []
    for path in sorted(saved.glob("*.npz")):
        with np.load(path, allow_pickle=False) as raw:
            geometry = postprocess(raw["points"][0], raw["mask"][0],
                                   float(raw["metric_scale"][0]))
        depth = np.load(capture / rows[path.stem]["depth"])
        height, width = geometry.depth_m.shape
        ys = np.minimum((np.arange(height) + .5) * depth.shape[0] // height, depth.shape[0] - 1).astype(int)
        xs = np.minimum((np.arange(width) + .5) * depth.shape[1] // width, depth.shape[1] - 1).astype(int)
        truth = depth[np.ix_(ys, xs)]
        valid = geometry.valid & np.isfinite(truth) & (truth > .1) & (truth < 8)
        error = np.abs(geometry.depth_m[valid] - truth[valid])
        output.append({"view_id": path.stem, "focal_diagonal": geometry.focal_diagonal,
                       "shift": geometry.shift, "valid_pixels": int(valid.sum()),
                       "median_abs_depth_error_m": float(np.median(error))})
    report = {"model": "MoGe-2 ViT-S Normal ONNX", "views": output,
              "median_of_view_medians_m": float(np.median([r["median_abs_depth_error_m"] for r in output])),
              "limitations": "Одна сцена; авторский PyTorch infer ещё не запущен для численного паритета."}
    destination = ROOT / "docs/lab_evidence/2026-12-04/moge2-onnx/metric-postprocess.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
