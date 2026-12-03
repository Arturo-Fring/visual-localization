"""Проверить отдельные геометрические операции на сохранённой RGB SfM-модели.

Запуск: .lab/envs/cpu-geometry/bin/python examples/library/evaluate_saved_triangulation.py
Модель берётся локально из .lab; GT, depth и query не читаются.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
import pycolmap

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from uirs.geometry.triangulation import View, triangulate, reprojection_errors
from uirs.geometry.bundle_adjustment import optimize_bundle


def load_tracks(model: Path, limit: int = 40):
    """Взять первые длинные треки и неизменённые камеры из COLMAP без GT."""
    reconstruction = pycolmap.Reconstruction(model)
    views = {}
    for image_id, image in reconstruction.images.items():
        matrix = np.eye(4)
        matrix[:3] = image.cam_from_world().matrix()
        views[image_id] = View(reconstruction.cameras[image.camera_id].calibration_matrix(), matrix)
    records = []
    for point_id, point in sorted(reconstruction.points3D.items()):
        if len(point.track.elements) < 3:
            continue
        observations = [(views[item.image_id], np.asarray(
            reconstruction.images[item.image_id].points2D[item.point2D_idx].xy))
            for item in point.track.elements]
        result = triangulate(observations)
        if result.positive_depth and np.isfinite(result.errors_px).all():
            records.append((point_id, np.asarray(point.xyz), observations, result))
        if len(records) >= limit:
            break
    return reconstruction, views, records


def evaluate(model: Path, output: Path) -> dict:
    """Сравнить DLT и фиксированно-позовую BA с сохранёнными SfM-точками."""
    reconstruction, views, records = load_tracks(model)
    if not records:
        raise ValueError("No valid multiview tracks")
    used_ids = sorted({image_id for _, _, obs, _ in records
                       for image_id, view in views.items() if any(view is v for v, _ in obs)})
    indices = {image_id: index for index, image_id in enumerate(used_ids)}
    view_identity = {id(view): indices[image_id] for image_id, view in views.items()
                     if image_id in indices}
    observations = [(view_identity[id(view)], point_index, xy)
                    for point_index, (_, _, obs, _) in enumerate(records)
                    for view, xy in obs]
    initial = np.asarray([record[3].point_world for record in records])
    bundle = optimize_bundle([views[i] for i in used_ids], initial, observations,
                             optimize_poses=False, translation_scale="unknown",
                             max_evaluations=30)
    colmap_errors = np.concatenate([reprojection_errors(point, obs)
                                    for _, point, obs, _ in records])
    dlt_errors = np.concatenate([result.errors_px for _, _, _, result in records])
    report = {
        "model": str(model), "scale": "unknown", "ground_truth_used": False,
        "images_in_model": len(reconstruction.images),
        "tracks_in_model": len(reconstruction.points3D),
        "evaluated_tracks": len(records), "evaluated_observations": len(observations),
        "median_min_ray_angle_deg": float(np.median([r.minimum_angle_deg for _, _, _, r in records])),
        "median_colmap_reprojection_px": float(np.median(colmap_errors)),
        "median_dlt_reprojection_px": float(np.median(dlt_errors)),
        "dlt_rms_px": bundle.initial_rms_px,
        "fixed_pose_ba_rms_px": bundle.final_rms_px,
        "ba_success": bundle.success,
        "limitations": ["Внутренняя ошибка репроекции не измеряет внешнюю точность поз.",
                        "Исходная SfM-модель построена по всем 32 кадрам и не служит независимой query-картой.",
                        "Масштаб сцены неизвестен; метрические ошибки 3D не приводятся."],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


if __name__ == "__main__":
    model = ROOT / ".lab/queue/house-dense-pycolmap/attempt-1796067611487531036/artifacts/models/0"
    output = ROOT / "docs/lab_evidence/2026-12-03/multiview/triangulation.json"
    print(json.dumps(evaluate(model, output), ensure_ascii=False, indent=2))
