"""Проверка сенсорного захвата Loop House и раздельных оценочных поз."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from math import atan2, cos, dist, sin
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    """Вычислить SHA256 файла кадра без доверия сохранённому индексу."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_capture(config: dict, capture: Path) -> dict:
    """Сверить N RGB-D кадров, K, GT и файлы с планом сессии.

    GT используется лишь для аудита. Возвращаемый отчёт содержит
    статистику, но не подмешивает истинные позы в сенсорный манифест.
    Depth — optical-Z в метрах; валидность задаётся near<Z<far.
    """
    saved = json.loads((capture / "config.json").read_text())
    if saved != config:
        raise ValueError("Сохранённый конфиг захвата отличается от плана")
    status = json.loads((capture / "status.json").read_text())
    if status["status"] != "passed":
        raise ValueError("Сессия захвата не завершилась успешно")
    provenance = json.loads((capture / "provenance.json").read_text())
    if provenance["world_sha256"] != config["world_sha256"]:
        raise ValueError("Мир захвата не совпадает с планом")
    optics = json.loads((capture / "camera.json").read_text())
    K = np.asarray(optics["K"], dtype=float).reshape(3, 3)
    if (optics["width"] != config["width"] or optics["height"] != config["height"]
            or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0):
        raise ValueError("Некорректная калибровка камеры")
    rows = json.loads((capture / "observations.json").read_text())
    planned = config["views"]
    if [row["id"] for row in rows] != [view["id"] for view in planned]:
        raise ValueError("Порядок или состав кадров отличается от плана")
    per_view = []
    rgb_hashes = []
    for row, view in zip(rows, planned):
        if row["width"] != optics["width"] or row["height"] != optics["height"]:
            raise ValueError("Размер кадра отличается от калибровки")
        for key in ("rgb", "depth"):
            path = capture / row[key]
            if sha256(path) != row["sha256"][path.name]:
                raise ValueError(f"SHA mismatch: {path}")
        rgb_hashes.append(row["sha256"][Path(row["rgb"]).name])
        depth = np.load(capture / row["depth"], mmap_mode="r")
        if depth.shape != (optics["height"], optics["width"]) or depth.dtype != np.float32:
            raise ValueError("Размерность или тип depth не совпадает с камерой")
        valid = np.isfinite(depth) & (depth > optics["near_m"]) & (depth < optics["far_m"])
        fraction = float(valid.mean())
        if abs(fraction - row["valid_depth_fraction"]) > 1e-6:
            raise ValueError("Статистика depth не совпала с файлом")
        truth = json.loads((capture / "evaluation" / f"{row['id']}.json").read_text())
        if truth["id"] != row["id"] or truth["stamp_ns"] != row["stamp_ns"]:
            raise ValueError("GT-поза не согласована с сенсорным временем")
        requested = view["pose"]
        actual = truth["actual_xyz_rpy"]
        yaw_error = atan2(sin(actual[5] - requested[5]), cos(actual[5] - requested[5]))
        per_view.append({"id": row["id"], "planned_place": view["planned_place"],
                         "rgb_std": row["rgb_std"],
                         "valid_depth_fraction": fraction,
                         "position_error_m": dist(actual[:3], requested[:3]),
                         "yaw_error_rad": abs(yaw_error),
                         "rgb_sha256": rgb_hashes[-1]})
    groups: dict[str, list[str]] = {}
    for view in per_view:
        groups.setdefault(view["rgb_sha256"], []).append(view["id"])
    return {"scene_id": config["scene_id"], "session_role": config["session_role"],
            "world_sha256": config["world_sha256"], "frame_count": len(rows),
            "counts_by_planned_place": dict(Counter(v["planned_place"] for v in per_view)),
            "min_valid_depth_fraction": min(v["valid_depth_fraction"] for v in per_view),
            "low_texture_frames_rgb_std_lt_10": [v["id"] for v in per_view
                                                  if v["rgb_std"] < 10],
            "identical_rgb_groups": [ids for ids in groups.values() if len(ids) > 1],
            "max_position_error_m": max(v["position_error_m"] for v in per_view),
            "max_yaw_error_rad": max(v["yaw_error_rad"] for v in per_view),
            "K": K.tolist(), "views": per_view}
