"""Построить облако, occupancy, TSDF и mesh из сохранённых RGB-D видов.

Запуск: MPLCONFIGDIR=/tmp/mpl-uirs .lab/envs/cpu-geometry/bin/python examples/library/build_rgbd_maps.py
Истинные позы используются только в режиме `oracle_gt_poses`; результат
не является RGB-only реконструкцией или картой проходимости.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from uirs.research.resources import require_memory_headroom

if __name__ == "__main__":
    try:
        require_memory_headroom()
    except RuntimeError as error:
        raise SystemExit(str(error)) from error

import gc
import numpy as np
import open3d as o3d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from uirs.maps.rgbd_surfaces import RgbdView, merge_clouds, integrate_persistent_tsdf, render_cloud, render_mesh_depth
from uirs.maps.occupancy import build_occupancy, OccupancyGrid


def load_view(capture: Path, row: dict, K: np.ndarray) -> RgbdView:
    """Проверить SHA RGB/depth и отдельно открыть GT-позу для map-authoring."""
    rgb_path = capture / row["rgb"]
    depth_path = capture / row["depth"]
    for path in (rgb_path, depth_path):
        expected = row["sha256"][path.name]
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"SHA mismatch: {path}")
    rgb = np.asarray(o3d.io.read_image(str(rgb_path)))
    depth = np.load(depth_path)
    pose = json.loads((capture / "evaluation" / f"{row['id']}.json").read_text())
    return RgbdView(row["id"], rgb, depth, K,
                    np.asarray(pose["T_world_optical"], dtype=float))


def run(output: Path, compact: Path) -> dict:
    """Сохранить представления, проверить загрузку и измерить виртуальный вид."""
    capture = ROOT / ".lab/queue/house-camera-dense-geometry/attempt-1796067457959691478/capture"
    rows = json.loads((capture / "observations.json").read_text())
    calibration = json.loads((capture / "camera.json").read_text())
    K = np.asarray(calibration["K"], dtype=float).reshape(3, 3)
    selected_ids = {f"grid_h0_r{row}_c{column}" for row in range(4) for column in (0, 2)}
    selected = [load_view(capture, row, K) for row in rows if row["id"] in selected_ids]
    heldout = load_view(capture, next(row for row in rows if row["id"] == "grid_h0_r1_c1"), K)
    if len(selected) != 8:
        raise ValueError("Expected eight selected views")
    output.mkdir(parents=True, exist_ok=True)
    compact.mkdir(parents=True, exist_ok=True)
    bank = [{"id": row["id"], "rgb": row["rgb"], "depth": row["depth"],
             "sha256": row["sha256"]} for row in rows if row["id"] in selected_ids]
    (output / "observation-bank.json").write_text(json.dumps(bank, ensure_ascii=False, indent=2) + "\n")

    started = time.perf_counter()
    cloud = merge_clouds(selected, voxel_m=.08)
    cloud_seconds = time.perf_counter() - started
    o3d.io.write_point_cloud(str(output / "cloud.ply"), cloud)
    del cloud
    reloaded_cloud = o3d.io.read_point_cloud(str(output / "cloud.ply"))

    started = time.perf_counter()
    occupancy = build_occupancy(selected, voxel_m=.2, stride=8)
    occupancy_seconds = time.perf_counter() - started
    occupancy.save(output / "occupancy.npz")
    del occupancy
    reloaded_occupancy = OccupancyGrid.load(output / "occupancy.npz")

    started = time.perf_counter()
    tsdf = integrate_persistent_tsdf(selected, voxel_m=.12)
    tsdf_seconds = time.perf_counter() - started
    tsdf.save(str(output / "tsdf.npz"))
    del tsdf
    gc.collect()
    reloaded_tsdf = o3d.t.geometry.VoxelBlockGrid.load(str(output / "tsdf.npz"))
    mesh = reloaded_tsdf.extract_triangle_mesh(weight_threshold=1.0).to_legacy()
    o3d.io.write_triangle_mesh(str(output / "mesh.ply"), mesh)
    del mesh
    reloaded_mesh = o3d.io.read_triangle_mesh(str(output / "mesh.ply"))

    predicted_rgb, predicted_depth = render_cloud(reloaded_cloud, heldout.K,
        heldout.T_world_optical, heldout.rgb.shape[1], heldout.rgb.shape[0])
    mesh_depth = render_mesh_depth(reloaded_mesh, heldout.K, heldout.T_world_optical,
                                   heldout.rgb.shape[1], heldout.rgb.shape[0])
    valid = np.isfinite(predicted_depth) & np.isfinite(heldout.depth_m)
    disagreement = np.abs(predicted_depth[valid] - heldout.depth_m[valid])
    mesh_valid = np.isfinite(mesh_depth) & np.isfinite(heldout.depth_m)
    mesh_disagreement = np.abs(mesh_depth[mesh_valid] - heldout.depth_m[mesh_valid])
    report = {
        "mode": "oracle_gt_poses", "input_views": [view.name for view in selected],
        "heldout_view": heldout.name, "depth_unit": "metre",
        "cloud_points": len(reloaded_cloud.points),
        "occupancy_occupied": len(reloaded_occupancy.occupied),
        "occupancy_free": len(reloaded_occupancy.free),
        "tsdf_active_blocks": reloaded_tsdf.hashmap().size(),
        "mesh_vertices": len(reloaded_mesh.vertices),
        "mesh_triangles": len(reloaded_mesh.triangles),
        "heldout_rendered_pixel_fraction": float(np.isfinite(predicted_depth).mean()),
        "heldout_joint_valid_fraction": float(valid.mean()),
        "heldout_depth_mae_m": float(np.mean(disagreement)) if len(disagreement) else None,
        "heldout_mesh_rendered_pixel_fraction": float(np.isfinite(mesh_depth).mean()),
        "heldout_mesh_joint_valid_fraction": float(mesh_valid.mean()),
        "heldout_mesh_depth_mae_m": float(np.mean(mesh_disagreement)) if len(mesh_disagreement) else None,
        "seconds": {"cloud": cloud_seconds, "occupancy": occupancy_seconds, "tsdf": tsdf_seconds},
        "bytes": {name: (output / name).stat().st_size for name in
                  ("cloud.ply", "occupancy.npz", "tsdf.npz", "mesh.ply")},
    }
    del reloaded_tsdf
    (compact / "spatial-results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    figure, axes = plt.subplots(1, 4, figsize=(15, 3.5))
    points = np.asarray(reloaded_cloud.points)
    axes[0].scatter(points[::10, 0], points[::10, 1], s=.3, c=points[::10, 2], cmap="viridis")
    axes[0].set_title("Облако: план XY, цвет=Z")
    axes[0].set_aspect("equal")
    axes[1].imshow(heldout.depth_m, vmin=0, vmax=8, cmap="turbo")
    axes[1].set_title("Отложенная глубина")
    axes[2].imshow(predicted_depth, vmin=0, vmax=8, cmap="turbo")
    axes[2].set_title("Виртуальная глубина облака")
    axes[3].imshow(mesh_depth, vmin=0, vmax=8, cmap="turbo")
    axes[3].set_title("Виртуальная глубина mesh")
    for axis in axes:
        axis.axis("off") if axis is not axes[0] else None
    figure.tight_layout()
    figure.savefig(compact / "spatial-map-and-render.png", dpi=140)
    plt.close(figure)
    return report


if __name__ == "__main__":
    print(json.dumps(run(ROOT / ".lab/results/spatial-map-pilot-2026-12-04",
                         ROOT / "docs/lab_evidence/2026-12-04/spatial-map"),
                     ensure_ascii=False, indent=2))
