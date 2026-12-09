#!/usr/bin/env python3
"""Создать отдельный сертификат обратного пилота youBot без смены миров."""

from __future__ import annotations

import json
from math import atan2, hypot
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uirs.research.lab import hash_file, write_json


def build() -> tuple[Path, Path]:
    """Записать E0→C0→W0 и SHA отдельного статического сертификата.

    Геометрия взята из уже сертифицированной сцены. Новый маршрут
    остаётся кандидатом до динамического прохода; это не подтверждает
    другие рёбра или локализацию.
    """
    world_root = ROOT / "robot/ros1/uirs_youbot_sim/worlds/loop_house"
    base = json.loads((world_root / "route-certificate.json").read_text())
    scene = json.loads((ROOT / "configs/scenarios/loop-house-dataset-v1.json").read_text())
    names = ["E0", "C0", "W0"]
    positions = [scene["nodes"][name] for name in names]
    headings = [atan2(b[1] - a[1], b[0] - a[0])
                for a, b in zip(positions, positions[1:])]
    waypoints = [[float(x), float(y), float(headings[min(i, len(headings)-1)])]
                 for i, (x, y) in enumerate(positions)]
    base["routes"]["pilot_reverse"] = {
        "node_ids": names, "waypoints": waypoints,
        "length_m": sum(hypot(b[0]-a[0], b[1]-a[1])
                        for a, b in zip(positions, positions[1:])),
        "status": "static_swept_disk_only; dynamic traversal pending"}
    certificate = world_root / "route-certificate-reverse-pilot.json"
    write_json(certificate, base)
    world = world_root / "loop_house_development.world"
    config = {"run_id": "loop_house_route_pilot_reverse", "route_id": "pilot_reverse",
              "certificate": str(certificate.resolve()),
              "certificate_sha256": hash_file(certificate),
              "world_path": str(world.resolve()), "world_sha256": hash_file(world),
              "speed": .12, "record_seconds": 95,
              "sensor_mode": "diagnostic RGB + odometry; exclude from dataset"}
    scenario = ROOT / "configs/scenarios/loop-house-route-pilot-reverse.json"
    write_json(scenario, config)
    return certificate, scenario


if __name__ == "__main__":
    print("\n".join(map(str, build())))
