"""Один локальный CPU-прогон UniDepth V2 Small на кадре Small House."""

from __future__ import annotations

import json
from pathlib import Path
import resource
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from uirs.research.resources import require_memory_headroom


def evaluate_saved_geometry(prediction: dict, capture: Path, row: dict) -> dict:
    """Сравнить Z и K с сенсорными/истинными данными только после inference."""
    import numpy as np

    depth = np.load(capture / row["depth"])
    predicted = prediction["depth"].squeeze()
    height, width = predicted.shape
    ys = np.clip(np.rint((np.arange(height) + .5) * depth.shape[0] / height - .5).astype(int),
                 0, depth.shape[0] - 1)
    xs = np.clip(np.rint((np.arange(width) + .5) * depth.shape[1] / width - .5).astype(int),
                 0, depth.shape[1] - 1)
    truth = depth[np.ix_(ys, xs)]
    valid = np.isfinite(truth) & (truth > .1) & (truth < 8) & np.isfinite(predicted)
    error = np.abs(predicted[valid] - truth[valid])
    camera = json.loads((capture / "camera.json").read_text())
    K = np.asarray(camera["K"], dtype=float).reshape(3, 3)
    K[0, 0] *= width / camera["width"]
    K[1, 1] *= height / camera["height"]
    return {"valid_pixels": int(valid.sum()), "median_abs_depth_error_m": float(np.median(error)),
            "mean_abs_relative_depth_error": float(np.mean(error / truth[valid])),
            "estimated_focal_px": [float(prediction["intrinsics"][0, i, i]) for i in (0, 1)],
            "reference_focal_px": [float(K[i, i]) for i in (0, 1)]}


def run() -> dict:
    """Сохранить глубину, лучи, pointmap, confidence, K и признаки."""
    require_memory_headroom(min_available_gib=4.0, min_swap_free_gib=1.0)
    resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))
    import numpy as np
    from PIL import Image
    from uirs.models.unidepth_v2 import load_cpu_model, predict

    capture = ROOT / ".lab/queue/house-camera-dense-geometry/attempt-1796067457959691478/capture"
    row = json.loads((capture / "observations.json").read_text())[0]
    rgb = np.asarray(Image.open(capture / row["rgb"]).convert("RGB").resize((224, 168)))
    started = perf_counter()
    model = load_cpu_model(ROOT / ".lab/downloads/unidepth-v2-vits14", resolution_level=0)
    load_seconds = perf_counter() - started
    started = perf_counter()
    result = predict(model, rgb)
    forward_seconds = perf_counter() - started
    output = ROOT / ".lab/results/unidepth-v2-small-cpu-2026-12-04"
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "first-view.npz", **result)
    depth = result["depth"].squeeze()
    valid = np.isfinite(depth) & (depth > 0)
    low, high = np.percentile(depth[valid], [2, 98])
    preview = np.clip((depth - low) * 255 / max(high - low, 1e-6), 0, 255)
    Image.fromarray(preview.astype(np.uint8)).save(
        ROOT / "docs/lab_evidence/2026-12-04/unidepth-v2-depth.png")
    report = {"model": "lpiccinelli/unidepth-v2-vits14",
              "source_commit": "8d8cfe4c7ee15297099983607febf0d4f32eb3d6",
              "input_size": [224, 168], "resolution_level": 0,
              "shapes": {key: list(value.shape) for key, value in result.items()},
              "depth_range_m": [float(depth[valid].min()), float(depth[valid].max())],
              "load_seconds": load_seconds, "forward_seconds": forward_seconds,
              "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "evaluation_only": evaluate_saved_geometry(result, capture, row),
              "limitations": "Один кадр одной сцены; K и глубина оценены после inference без настройки модели."}
    (ROOT / "docs/lab_evidence/2026-12-04/unidepth-v2-cpu.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
