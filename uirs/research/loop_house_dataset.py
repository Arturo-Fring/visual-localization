"""Планирование независимых RGB-D сессий Loop House для FreeCamera."""

from __future__ import annotations

from math import atan2, cos, sin
from pathlib import Path
from collections.abc import Mapping

import numpy as np


def camera_session(config: Mapping, session: Mapping,
                   world: Path, world_sha256: str) -> dict:
    """Получить конфиг съёмки вдоль маршрута без чтения будущих кадров.

    На каждом ориентированном ребре снимаются точки при t=0.15,0.50,0.85.
    Для середины метка `transition`, для концов — ближайший узел.
    Относительный yaw из расписания прибавляется к направлению хода;
    независимый seed меняет смещение поперёк оси не более 8 см.
    GT-метки хранятся в плане, но не попадают в sensor observations.
    """
    nodes = config["nodes"]
    rng = np.random.default_rng(int(session["seed"]))
    views = []
    for edge_index, (a, b) in enumerate(zip(session["route"], session["route"][1:])):
        start, end = np.asarray(nodes[a], dtype=float), np.asarray(nodes[b], dtype=float)
        direction = end - start
        length = float(np.linalg.norm(direction))
        normal = np.array([-direction[1], direction[0]]) / length
        heading = atan2(direction[1], direction[0])
        for offset_index, fraction in enumerate((.15, .5, .85)):
            xy = start + fraction * direction + rng.uniform(-.08, .08) * normal
            camera_offset = session["camera_yaw_schedule_rad"][
                (3 * edge_index + offset_index) % len(session["camera_yaw_schedule_rad"])]
            yaw = atan2(sin(heading + camera_offset), cos(heading + camera_offset))
            place = a if offset_index == 0 else b if offset_index == 2 else "transition"
            views.append({"id": f"{session['role']}_{len(views):03d}",
                          "pose": [float(xy[0]), float(xy[1]),
                                   session["camera_height_m"], 0., .05, yaw],
                          "planned_place": place, "route_edge": [a, b],
                          "edge_fraction": fraction})
    if len(views) > 100:
        raise ValueError("Лимит текущего FreeCamera-сценария — 100 видов")
    camera = config["camera"]
    return {"scene_id": config["scene_id"], "session_role": session["role"],
            "session_seed": session["seed"], "lighting": session["lighting"],
            "world_path": str(world.resolve()), "world_sha256": world_sha256,
            "model_name": f"uirs_loop_{session['role']}_camera",
            "namespace": f"/uirs_loop_{session['role']}",
            "width": camera["rgbd_width"], "height": camera["rgbd_height"],
            "horizontal_fov": camera["horizontal_fov_rad"],
            "near_m": .08, "far_m": 15., "update_hz": 5.,
            "capture_mode": "oracle_free_camera_static; robot route is separate",
            "views": views}
