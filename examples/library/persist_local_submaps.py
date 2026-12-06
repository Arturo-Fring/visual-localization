"""Сохранить, загрузить и объединить локальные RGB-D подкарты Small House."""

from pathlib import Path
import json
import resource
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import open3d as o3d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from examples.library.build_rgbd_maps import load_view
from uirs.maps.local_submaps import group_by_distance, load_submaps, merge_submaps, save_submaps
from uirs.maps.rgbd_surfaces import point_cloud
from uirs.research.view_planning import surface_cells
from uirs.research.resources import require_memory_headroom


def run() -> dict:
    """Проверить перезагрузку и слияние геометрии без новой оценки поз."""
    require_memory_headroom(min_available_gib=4.0, min_swap_free_gib=1.0)
    resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))
    capture = ROOT / ".lab/queue/house-camera-dense-geometry/attempt-1796067457959691478/capture"
    rows = json.loads((capture / "observations.json").read_text())
    K = np.asarray(json.loads((capture / "camera.json").read_text())["K"], dtype=float).reshape(3, 3)
    ids = {f"grid_h0_r{r}_c{c}" for r in range(4) for c in (0, 2)}
    views = [load_view(capture, row, K) for row in rows if row["id"] in ids]
    groups = group_by_distance(views, radius_m=1.2, max_views=3)
    output = ROOT / ".lab/results/local-submaps-2026-12-06"
    save_submaps(groups, output)
    restored = load_submaps(output)
    merged_views = merge_submaps(restored)
    if len(merged_views.views) != len(views):
        raise AssertionError("Число уникальных видов изменилось после загрузки")
    clouds = []
    cell_sets = []
    group_rows = []
    for group in restored:
        cloud = o3d.geometry.PointCloud()
        for view in group.views:
            cloud += point_cloud(view, stride=4)
        cloud = cloud.voxel_down_sample(.08)
        o3d.io.write_point_cloud(str(output / f"{group.name}.ply"), cloud)
        cells = surface_cells(np.asarray(cloud.points), .15)
        clouds.append(cloud)
        cell_sets.append(cells)
        group_rows.append({"name": group.name, "views": [view.name for view in group.views],
                           "cloud_points": len(cloud.points), "surface_cells": len(cells)})
    merged_cloud = o3d.geometry.PointCloud()
    for cloud in clouds:
        merged_cloud += cloud
    merged_cloud = merged_cloud.voxel_down_sample(.08)
    o3d.io.write_point_cloud(str(output / "merged-cloud.ply"), merged_cloud)
    all_cells = set().union(*cell_sets)
    overlaps = [{"a": restored[i].name, "b": restored[j].name,
                 "intersection_cells": len(cell_sets[i] & cell_sets[j]),
                 "jaccard": len(cell_sets[i] & cell_sets[j]) / len(cell_sets[i] | cell_sets[j])}
                for i in range(len(restored)) for j in range(i + 1, len(restored))]
    figure, axis = plt.subplots(figsize=(6, 5))
    for index, group in enumerate(restored):
        centers = np.array([view.T_world_optical[:2, 3] for view in group.views])
        directions = np.array([view.T_world_optical[:2, 2] for view in group.views])
        axis.scatter(centers[:, 0], centers[:, 1], label=group.name, s=35)
        axis.quiver(centers[:, 0], centers[:, 1], directions[:, 0], directions[:, 1],
                   angles="xy", scale_units="xy", scale=3)
    axis.set_aspect("equal");axis.grid(alpha=.3);axis.legend();axis.set(xlabel="X, м", ylabel="Y, м")
    figure.tight_layout()
    evidence = ROOT / "docs/lab_evidence/2026-12-06"
    figure.savefig(evidence / "local-submap-cameras.png", dpi=140)
    plt.close(figure)
    report = {"mode": "oracle_gt_poses_rgbd", "input_views": len(views),
              "submap_count": len(restored), "groups": group_rows,
              "merged_unique_views": len(merged_views.views),
              "merged_cloud_points": len(merged_cloud.points),
              "union_surface_cells": len(all_cells), "overlaps": overlaps,
              "stored_view_files": len(list((output / "views").glob("*.npz"))),
              "bytes": sum(path.stat().st_size for path in output.rglob("*") if path.is_file()),
              "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    (evidence / "local-submaps.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
