"""Сохранение сенсорного кадра FreeCamera отдельно от истинной позы."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from uirs.geometry.camera_frames import world_from_optical
from uirs.research.free_camera import CameraSettings
from uirs.research.lab import hash_file, write_json


def save_view(
    output: Path, view: dict[str, Any], rgb: Any, depth: Any,
    pose: list[float], bridge: Any, settings: CameraSettings | None = None,
) -> dict[str, Any]:
    """Сохранить RGB/depth в views и GT в evaluation, вернуть только сенсорную запись.

    Глубина optical-Z измеряется в метрах и имеет размер H×W. RGB имеет
    размер H×W×3. `pose` — фактические xyz/rpy камеры в мире (м, рад),
    предназначенные лишь для оценки и не включаемые в возвращаемый словарь.
    """
    import cv2
    import numpy as np

    destination = output / "views" / view["id"]
    destination.mkdir(parents=True, exist_ok=False)
    color = bridge.imgmsg_to_cv2(rgb, desired_encoding="bgr8")
    if depth.encoding != "32FC1":
        raise ValueError("Expected float32 optical-axis depth in metres, got " + depth.encoding)
    distances = np.asarray(
        bridge.imgmsg_to_cv2(depth, desired_encoding="passthrough"), dtype=np.float32
    )
    if distances.shape != color.shape[:2]:
        raise ValueError("RGB/depth dimensions differ")
    if not cv2.imwrite(str(destination / "rgb.png"), color):
        raise RuntimeError("RGB write failed")
    np.save(destination / "depth_m.npy", distances, allow_pickle=False)
    # Неверные лучи сохраняются, но исключаются из статистики глубины.
    finite_distances = np.where(np.isfinite(distances), distances, 0)
    optics = settings or CameraSettings()
    valid = (finite_distances > optics.near_m) & (finite_distances < optics.far_m)
    observed = {
        "id": view["id"],
        "stamp_ns": rgb.header.stamp.to_nsec(),
        "rgb": str((destination / "rgb.png").relative_to(output)),
        "depth": str((destination / "depth_m.npy").relative_to(output)),
        "depth_encoding": "float32 metres, optical Z; invalid NaN/Inf retained",
        "width": rgb.width,
        "height": rgb.height,
        "valid_depth_fraction": float(valid.mean()),
        "rgb_std": float(color.std()),
        "near_depth_fraction": float((valid & (finite_distances < 0.3)).mean()),
        "sha256": {path.name: hash_file(path) for path in destination.iterdir()},
    }
    truth = {
        "id": view["id"],
        "stamp_ns": observed["stamp_ns"],
        "requested_xyz_rpy": view["pose"],
        "actual_xyz_rpy": pose,
        "T_world_optical": world_from_optical(pose),
        "use": "evaluation or explicitly declared map-authoring only; not localizer input",
    }
    write_json(output / "evaluation" / (view["id"] + ".json"), truth)
    write_json(destination / "observation.json", observed)
    return observed
