"""Сравнить RGB-D и MoGe-2 графы перекрытия без нового инференса."""

from __future__ import annotations

import json
from pathlib import Path
import resource
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.stats import spearmanr

from examples.library.build_rgbd_maps import load_view
from uirs.geometry.moge_postprocess import postprocess
from uirs.maps.overlap import bidirectional_overlap
from uirs.maps.rgbd_surfaces import RgbdView
from uirs.research.resources import require_memory_headroom


def resize_view(view: RgbdView, height: int, width: int) -> RgbdView:
    """Согласовать GT-глубину, RGB и K с сеткой предсказания.

    Центры пикселей связаны формулой u'=(u+0.5)·W'/W−0.5. Глубина
    выбирается ближайшим соседом: интерполяция через разрыв поверхности
    создала бы несуществующую геометрию.
    """
    old_h, old_w = view.depth_m.shape
    ys = np.clip(np.rint((np.arange(height) + .5) * old_h / height - .5).astype(int),
                 0, old_h - 1)
    xs = np.clip(np.rint((np.arange(width) + .5) * old_w / width - .5).astype(int),
                 0, old_w - 1)
    K = view.K.copy()
    K[0, 0] *= width / old_w
    K[1, 1] *= height / old_h
    K[0, 2] = (K[0, 2] + .5) * width / old_w - .5
    K[1, 2] = (K[1, 2] + .5) * height / old_h - .5
    rgb = np.asarray(Image.fromarray(view.rgb).resize((width, height)))
    return RgbdView(view.name, rgb, view.depth_m[np.ix_(ys, xs)], K,
                    view.T_world_optical)


def compare_graphs(sensor: dict[str, RgbdView], predicted: dict[str, RgbdView],
                   depth_tolerance_m: float = .2) -> dict:
    """Сравнить 28 весов и бинарные рёбра при двух фиксированных порогах."""
    ids = sorted(sensor)
    if set(ids) != set(predicted):
        raise ValueError("Графы должны иметь одинаковые ID")
    rows = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            gt = bidirectional_overlap(sensor[a], sensor[b], pixel_stride=4,
                                       voxel_m=.15, depth_tolerance_m=depth_tolerance_m)
            model = bidirectional_overlap(predicted[a], predicted[b], pixel_stride=4,
                                          voxel_m=.15, depth_tolerance_m=depth_tolerance_m)
            rows.append({"a": a, "b": b, "sensor": gt.__dict__, "moge2": model.__dict__})
    oracle = np.asarray([row["sensor"]["harmonic_mean"] for row in rows])
    estimate = np.asarray([row["moge2"]["harmonic_mean"] for row in rows])
    thresholds = {}
    for threshold in (.5, .7):
        first, second = oracle >= threshold, estimate >= threshold
        union = int(np.sum(first | second))
        thresholds[str(threshold)] = {"sensor_edges": int(first.sum()),
                                      "moge2_edges": int(second.sum()),
                                      "intersection": int(np.sum(first & second)),
                                      "jaccard": float(np.sum(first & second) / union) if union else 1.}
    correlation = spearmanr(oracle, estimate).statistic
    return {"ids": ids, "pairs": rows, "depth_tolerance_m": depth_tolerance_m,
            "spearman_harmonic": float(correlation) if np.isfinite(correlation) else None,
            "median_abs_harmonic_difference": float(np.median(np.abs(oracle - estimate))),
            "thresholds": thresholds}


def run() -> dict:
    """Открыть только сохранённые предсказания и GT для оценки карт."""
    require_memory_headroom(min_available_gib=3.5, min_swap_free_gib=1.0)
    resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))
    capture = ROOT / ".lab/queue/house-camera-dense-geometry/attempt-1796067457959691478/capture"
    rows = {row["id"]: row for row in json.loads((capture / "observations.json").read_text())}
    K = np.asarray(json.loads((capture / "camera.json").read_text())["K"],
                   dtype=float).reshape(3, 3)
    saved = ROOT / ".lab/results/moge2-onnx-cpu-2026-12-04"
    sensor, moge = {}, {}
    depth_rows = []
    for path in sorted(saved.glob("*.npz")):
        raw = np.load(path, allow_pickle=False)
        geometry = postprocess(raw["points"][0], raw["mask"][0],
                               float(raw["metric_scale"][0]))
        source = load_view(capture, rows[path.stem], K)
        height, width = geometry.depth_m.shape
        reference = resize_view(source, height, width)
        sensor[path.stem] = reference
        moge[path.stem] = RgbdView(path.stem, reference.rgb,
                                   geometry.depth_m.astype(np.float32), geometry.K,
                                   source.T_world_optical)
        valid = geometry.valid & np.isfinite(reference.depth_m)
        depth_rows.append({"id": path.stem, "valid_pixels": int(valid.sum()),
                           "median_abs_depth_m": float(np.median(np.abs(
                               geometry.depth_m[valid] - reference.depth_m[valid]))),
                           "focal_ratio_to_sensor": float(geometry.K[0, 0] / reference.K[0, 0])})
    graph = compare_graphs(sensor, moge)
    graph["tolerance_sweep"] = {}
    for tolerance in (.5, 1.0):
        comparison = compare_graphs(sensor, moge, depth_tolerance_m=tolerance)
        graph["tolerance_sweep"][str(tolerance)] = {
            key: comparison[key] for key in ("spearman_harmonic",
                                         "median_abs_harmonic_difference", "thresholds")}
    graph.update({"pose_source": "oracle_GT_for_both_graphs", "depth_sources":
                  ["sensor_optical_Z_m", "moge2_postprocessed_metric_prediction"],
                  "views": depth_rows,
                  "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    evidence = ROOT / "docs/lab_evidence/2026-12-07"
    (evidence / "saved-geometry-overlap-graphs.json").write_text(
        json.dumps(graph, ensure_ascii=False, indent=2) + "\n")
    xy = np.asarray([(row["sensor"]["harmonic_mean"], row["moge2"]["harmonic_mean"])
                     for row in graph["pairs"]])
    fig, axis = plt.subplots(figsize=(5, 5))
    axis.scatter(xy[:, 0], xy[:, 1]); axis.plot([0, 1], [0, 1], color="gray")
    axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Сенсорная Z + GT-поза",
             ylabel="MoGe-2 Z + GT-поза", title="Перекрытие 28 пар")
    axis.grid(alpha=.3); fig.tight_layout()
    fig.savefig(evidence / "saved-geometry-overlap-graphs.png", dpi=150)
    plt.close(fig)
    return {key: value for key, value in graph.items() if key != "pairs"}


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
