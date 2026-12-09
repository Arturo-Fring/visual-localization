#!/usr/bin/env python3
"""Подготовить два дополнительных открытых FreeCamera прохода Loop House."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uirs.research.lab import hash_file, write_json
from uirs.research.loop_house_dataset import camera_session


def build() -> list[Path]:
    """Зафиксировать новые route/yaw/height без чтения RGB или test.

    Оба прохода используют прежнее освещение development, поэтому
    сравнение направления не смешивается с новым вариантом света.
    Позиции смещаются независимо по seed, а кадры остаются скрыты до
    запуска съёмки.
    """
    scene = json.loads((ROOT / "configs/scenarios/loop-house-dataset-v1.json").read_text())
    original = next(row for row in scene["sessions"] if row["role"] == "development")
    world = ROOT / "robot/ros1/uirs_youbot_sim/worlds/loop_house/loop_house_development.world"
    sessions = [
        {**original, "role": "development_reverse", "seed": 505,
         "route": list(reversed(original["route"])),
         "camera_yaw_schedule_rad": [0., -1.57, 1.57], "camera_height_m": .75},
        {**original, "role": "development_cross", "seed": 606,
         "route": ["W0", "W1", "C1", "C2", "E2", "E1", "C1", "C0", "S", "C0", "E0"],
         "camera_yaw_schedule_rad": [-1.57, 1.57, 0.], "camera_height_m": 1.1},
    ]
    output = []
    for session in sessions:
        config = camera_session(scene, session, world, hash_file(world))
        path = ROOT / "configs/scenarios" / f"loop-house-camera-{session['role']}.json"
        write_json(path, config)
        output.append(path)
    return output


if __name__ == "__main__":
    print("\n".join(str(path) for path in build()))
