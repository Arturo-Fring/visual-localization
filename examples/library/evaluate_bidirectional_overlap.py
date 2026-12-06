"""Измерить асимметричное RGB-D перекрытие восьми видов Small House."""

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

from examples.library.build_rgbd_maps import load_view
from uirs.maps.overlap import bidirectional_overlap
from uirs.research.resources import require_memory_headroom


def run() -> dict:
    """Сохранить направленные доли и матрицу на известных GT-позах.

    Все восемь кадров относятся к банку карты; независимый query здесь
    не используется. Это oracle-анализ геометрии, не локализация.
    """
    require_memory_headroom(min_available_gib=4.0, min_swap_free_gib=1.0)
    capture = ROOT / ".lab/queue/house-camera-dense-geometry/attempt-1796067457959691478/capture"
    rows = json.loads((capture / "observations.json").read_text())
    K = np.asarray(json.loads((capture / "camera.json").read_text())["K"],
                   dtype=float).reshape(3, 3)
    ids = [f"grid_h0_r{row}_c{column}" for row in range(4) for column in (0, 2)]
    indexed = {row["id"]: row for row in rows}
    views = [load_view(capture, indexed[name], K) for name in ids]
    directed = np.eye(len(views), dtype=float)
    results = []
    for i, first in enumerate(views):
        for j in range(i + 1, len(views)):
            overlap = bidirectional_overlap(first, views[j], pixel_stride=4,
                                            voxel_m=.1, depth_tolerance_m=.15)
            directed[i, j] = overlap.a_visible_in_b
            directed[j, i] = overlap.b_visible_in_a
            results.append({"a": first.name, "b": views[j].name,
                            **overlap.__dict__})
    evidence = ROOT / "docs/lab_evidence/2026-12-07"
    report = {"ids": ids, "pose_mode": "oracle_gt_evaluation_only",
              "pixel_stride": 4, "voxel_m": .1, "depth_tolerance_m": .15,
              "pairs": results, "directed_overlap": directed.tolist(),
              "mean_directional_asymmetry": float(np.mean(
                  [abs(row["a_visible_in_b"] - row["b_visible_in_a"]) for row in results])),
              "median_harmonic_overlap": float(np.median(
                  [row["harmonic_mean"] for row in results])),
              "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    (evidence / "bidirectional-overlap.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    fig, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(directed, vmin=0, vmax=1, cmap="viridis")
    axis.set(xticks=range(len(ids)), yticks=range(len(ids)),
             xticklabels=ids, yticklabels=ids,
             xlabel="Вид B", ylabel="Поверхность вида A",
             title="Доля поверхности A, видимая из B")
    axis.tick_params(axis="x", labelrotation=60)
    fig.colorbar(image, ax=axis, label="Направленное перекрытие")
    fig.tight_layout()
    fig.savefig(evidence / "bidirectional-overlap.png", dpi=150)
    plt.close(fig)
    return {key: value for key, value in report.items()
            if key not in ("pairs", "directed_overlap")}


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
