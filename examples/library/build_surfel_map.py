"""Построить surfel-карту из reference-облака и проверить отложенные виды."""

from pathlib import Path
import argparse
import json
import resource
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import open3d as o3d
from PIL import Image

from examples.library.build_rgbd_maps import load_view
from uirs.maps.render_evaluation import compare_depth
from uirs.maps.rgbd_surfaces import render_mesh_depth
from uirs.maps.surfels import SurfelMap, from_cloud
from uirs.research.resources import require_memory_headroom


def run(radius_m: float = .06) -> dict:
    """Сохранить диски и оценить виртуальную Z-глубину без query-интеграции."""
    require_memory_headroom(min_available_gib=4.0, min_swap_free_gib=1.0)
    resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))
    map_dir = ROOT / ".lab/results/spatial-map-pilot-2026-12-04"
    capture = ROOT / ".lab/queue/house-camera-dense-geometry/attempt-1796067457959691478/capture"
    rows = json.loads((capture / "observations.json").read_text())
    K = np.asarray(json.loads((capture / "camera.json").read_text())["K"], dtype=float).reshape(3, 3)
    reference_ids = {f"grid_h0_r{r}_c{c}" for r in range(4) for c in (0, 2)}
    cloud = o3d.io.read_point_cloud(str(map_dir / "cloud.ply"))
    surfels = from_cloud(cloud, radius_m=radius_m, normal_neighbours=24)
    mesh = surfels.to_mesh(sides=6)
    suffix = f"r{round(radius_m * 1000):03d}mm"
    output = ROOT / f".lab/results/surfel-map-2026-12-06-{suffix}"
    output.mkdir(parents=True, exist_ok=True)
    surfels.save(output / "surfels.npz")
    o3d.io.write_triangle_mesh(str(output / "surfel-disks.ply"), mesh)
    restored = SurfelMap.load(output / "surfels.npz")
    metrics = []
    for row in rows:
        if row["id"] in reference_ids:
            continue
        view = load_view(capture, row, K)
        height, width = view.depth_m.shape
        virtual = render_mesh_depth(mesh, K, view.T_world_optical, width, height)
        metrics.append({"id": row["id"], **compare_depth(virtual, view.depth_m)})
    keys = ("coverage_of_measured", "mae_m", "false_front_fraction", "agree_fraction", "hole_fraction")
    summary = {"representation": "two-sided six-triangle surfel disks",
               "source": "eight-view oracle RGB-D reference cloud, voxel 0.08 m",
               "radius_m": radius_m, "normal_neighbours": 24,
               "surfel_count": len(restored.points_m), "triangle_count": len(mesh.triangles),
               "query_count": len(metrics),
               "mean": {key: float(np.mean([row[key] for row in metrics])) for key in keys},
               "bytes": {name: (output / name).stat().st_size
                         for name in ("surfels.npz", "surfel-disks.ply")},
               "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               "views": metrics}
    evidence = ROOT / "docs/lab_evidence/2026-12-06"
    (evidence / f"surfel-evaluation-{suffix}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    coverage = np.asarray([row["coverage_of_measured"] for row in metrics])
    Image.fromarray((coverage[:, None] * 255).astype(np.uint8)).resize(
        (120, len(metrics) * 12), Image.Resampling.NEAREST).save(evidence / f"surfel-coverage-{suffix}.png")
    return {key: value for key, value in summary.items() if key != "views"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radius-m", type=float, default=.06)
    args = parser.parse_args()
    print(json.dumps(run(args.radius_m), ensure_ascii=False, indent=2))
