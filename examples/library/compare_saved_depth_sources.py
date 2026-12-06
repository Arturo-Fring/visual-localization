"""Сопоставить сохранённые DA3, UniDepth и MoGe с сенсорной глубиной."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image
from scipy.stats import spearmanr

from examples.library.build_rgbd_maps import load_view
from examples.library.compare_saved_geometry_graphs import resize_view
from uirs.geometry.moge_postprocess import postprocess


def depth_metrics(predicted: np.ndarray, measured: np.ndarray,
                  metric: bool) -> dict:
    """Сравнить одинаковые пиксели; oracle-масштаб отдельно от raw-ошибки.

    Для неметрического прогноза s=argmin Σ(s·Z_pred−Z_sensor)²
    подбирается по GT **только для диагностики**, не для карты.
    """
    valid = (np.isfinite(predicted) & (predicted > 0) &
             np.isfinite(measured) & (measured > 0))
    x, y = predicted[valid].astype(float), measured[valid].astype(float)
    scale = float(np.dot(x, y) / np.dot(x, x)) if not metric else 1.
    return {"valid_pixels": int(valid.sum()), "metric_input": metric,
            "spearman": float(spearmanr(x, y).statistic),
            "oracle_scale_only_for_evaluation": scale if not metric else None,
            "median_abs_depth_m": float(np.median(np.abs(scale * x - y)))
            if metric else None,
            "oracle_scaled_median_abs_m": float(np.median(np.abs(scale * x - y)))
            if not metric else None}


def run() -> dict:
    """Не запускать модели повторно и сохранить явно разделённые масштабы."""
    capture = ROOT / ".lab/queue/house-camera-dense-geometry/attempt-1796067457959691478/capture"
    rows = {row["id"]: row for row in json.loads((capture / "observations.json").read_text())}
    K = np.asarray(json.loads((capture / "camera.json").read_text())["K"],
                   dtype=float).reshape(3, 3)
    sensor = {name: resize_view(load_view(capture, rows[name], K), 168, 224)
              for name in ("grid_h0_r0_c0", "grid_h0_r1_c1", "grid_h0_r2_c2")}
    output = {"grid_size_hw": [168, 224], "sensor_K_rescaled":
              sensor["grid_h0_r0_c0"].K.tolist(), "sources": []}
    with np.load(ROOT / ".lab/results/unidepth-v2-small-cpu-2026-12-04/first-view.npz") as data:
        name = "grid_h0_r0_c0"
        depth = data["depth"][0, 0]
        output["sources"].append({"model": "UniDepth V2 Small", "view": name,
                                  "estimated_K": data["intrinsics"][0].tolist(),
                                  "pointmap_z_max_difference": float(np.max(np.abs(
                                      data["points"][0, 2] - depth))),
                                  **depth_metrics(depth, sensor[name].depth_m, True)})
    for name in sensor:
        path = ROOT / ".lab/results/moge2-onnx-cpu-2026-12-04" / f"{name}.npz"
        with np.load(path) as raw:
            geometry = postprocess(raw["points"][0], raw["mask"][0],
                                   float(raw["metric_scale"][0]))
        output["sources"].append({"model": "MoGe-2 postprocessed", "view": name,
                                  "estimated_K": geometry.K.tolist(),
                                  **depth_metrics(geometry.depth_m, sensor[name].depth_m, True)})
    with np.load(ROOT / ".lab/results/da3-small-two-frames.npz") as data:
        if int(data["is_metric"]) != 0:
            raise ValueError("Ожидался неметрический DA3 checkpoint")
        for i, name in enumerate(("grid_h0_r1_c1", "grid_h0_r2_c2")):
            rgb = np.asarray(Image.fromarray(sensor[name].rgb).resize((224, 168)))
            if np.mean(np.abs(rgb.astype(float) - data["processed_images"][i])) > 2:
                raise ValueError("DA3-кадр не совпадает с заявленным видом")
            output["sources"].append({"model": "DA3 Small, two-view", "view": name,
                                      "estimated_K": data["intrinsics"][i].tolist(),
                                      "estimated_extrinsic_3x4": data["extrinsics"][i].tolist(),
                                      **depth_metrics(data["depth"][i],
                                                      sensor[name].depth_m, False)})
    path = ROOT / "docs/lab_evidence/2026-12-07/saved-depth-sources.json"
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    return output


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
