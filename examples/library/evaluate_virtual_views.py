"""Проверить сохранённую RGB-D карту на 24 отложенных видах Small House.

Используются истинные позы только для oracle-оценки геометрии карты.
Карта построена ранее из восьми reference; query не интегрируются.
"""

from __future__ import annotations

import json
from pathlib import Path
import resource
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import open3d as o3d
from PIL import Image

from uirs.maps.render_evaluation import compare_depth
from uirs.maps.rgbd_surfaces import render_cloud, render_mesh_depth
from uirs.research.resources import require_memory_headroom
from examples.library.build_rgbd_maps import load_view


def run() -> dict:
    """Сохранить покадровые метрики и тепловую карту покрытия двух представлений."""
    require_memory_headroom(min_available_gib=4.0, min_swap_free_gib=1.0)
    resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))
    capture = ROOT / ".lab/queue/house-camera-dense-geometry/attempt-1796067457959691478/capture"
    rows = json.loads((capture / "observations.json").read_text())
    K = np.asarray(json.loads((capture / "camera.json").read_text())["K"], dtype=float).reshape(3, 3)
    reference_ids = {f"grid_h0_r{r}_c{c}" for r in range(4) for c in (0, 2)}
    query = [row for row in rows if row["id"] not in reference_ids]
    map_dir = ROOT / ".lab/results/spatial-map-pilot-2026-12-04"
    cloud = o3d.io.read_point_cloud(str(map_dir / "cloud.ply"))
    mesh = o3d.io.read_triangle_mesh(str(map_dir / "mesh.ply"))
    output = ROOT / ".lab/results/virtual-view-evaluation-2026-12-06"
    output.mkdir(parents=True, exist_ok=True)
    results = []
    coverages = []
    for row in query:
        view = load_view(capture, row, K)
        height, width = view.depth_m.shape
        started = perf_counter()
        _, cloud_depth = render_cloud(cloud, K, view.T_world_optical, width, height)
        cloud_seconds = perf_counter() - started
        started = perf_counter()
        mesh_depth = render_mesh_depth(mesh, K, view.T_world_optical, width, height)
        mesh_seconds = perf_counter() - started
        cloud_metrics = compare_depth(cloud_depth, view.depth_m)
        mesh_metrics = compare_depth(mesh_depth, view.depth_m)
        results.append({"id": row["id"], "cloud": cloud_metrics, "mesh": mesh_metrics,
                        "seconds": {"cloud": cloud_seconds, "mesh": mesh_seconds}})
        coverages.append([cloud_metrics["coverage_of_measured"],
                          mesh_metrics["coverage_of_measured"]])
    matrix = np.asarray(coverages)
    image = np.clip(matrix * 255, 0, 255).astype(np.uint8)
    compact = ROOT / "docs/lab_evidence/2026-12-06"
    compact.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).resize((160, len(query) * 12), Image.Resampling.NEAREST).save(
        compact / "virtual-view-coverage.png")
    summary = {"reference_count": len(reference_ids), "query_count": len(query),
               "pose_mode": "oracle_gt_evaluation_only",
               "representation": {"cloud_bytes": (map_dir / "cloud.ply").stat().st_size,
                                  "mesh_bytes": (map_dir / "mesh.ply").stat().st_size},
               "mean_coverage": {"cloud": float(matrix[:, 0].mean()),
                                 "mesh": float(matrix[:, 1].mean())},
               "views": results,
               "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    (compact / "virtual-view-evaluation.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return {key: value for key, value in summary.items() if key != "views"}


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
