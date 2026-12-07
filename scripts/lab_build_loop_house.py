#!/usr/bin/env python3
"""Создать четыре SDF-варианта Loop House и статический сертификат путей."""

from __future__ import annotations

import hashlib
import json
from math import atan2, hypot
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uirs.research.loop_house_world import build_world, certify_centerlines
from uirs.research.loop_house_dataset import camera_session


def build(config_path: Path, output: Path) -> dict:
    """Зафиксировать SDF и SHA конфигурации без запуска Gazebo."""
    source = config_path.read_bytes()
    config = json.loads(source)
    certificate = certify_centerlines(config)
    output.mkdir(parents=True, exist_ok=True)
    variants = {}
    for session in config["sessions"]:
        lighting = session["lighting"]
        sdf = build_world(config, lighting)
        ET.fromstring(sdf)
        path = output / f"loop_house_{session['role']}.world"
        path.write_text(sdf)
        variants[session["role"]] = {"path": str(path.relative_to(ROOT)),
                                     "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                     "lighting": lighting}
        session_config = camera_session(config, session, path,
                                        variants[session["role"]]["sha256"])
        camera_path = ROOT / "configs/scenarios" / f"loop-house-camera-{session['role']}.json"
        camera_path.write_text(json.dumps(session_config, ensure_ascii=False,
                                          indent=2) + "\n")
        variants[session["role"]]["camera_config"] = str(camera_path.relative_to(ROOT))
        variants[session["role"]]["planned_views"] = len(session_config["views"])
        if session["role"] == "reference":
            pilot = {**session_config, "session_role": "pilot_excluded",
                     "views": session_config["views"][:3],
                     "capture_mode": "diagnostic_only; exclude from all dataset splits"}
            (ROOT / "configs/scenarios/loop-house-camera-pilot.json").write_text(
                json.dumps(pilot, ensure_ascii=False, indent=2) + "\n")
    routes = {}
    for session in config["sessions"]:
        names = session["route"]
        positions = [config["nodes"][name] for name in names]
        headings = [atan2(b[1]-a[1], b[0]-a[0])
                    for a, b in zip(positions, positions[1:])]
        waypoints = [[float(x), float(y), float(headings[min(i, len(headings)-1)])]
                     for i, (x, y) in enumerate(positions)]
        routes[session["role"]] = {"waypoints": waypoints,
            "node_ids": names,
            "length_m": sum(hypot(b[0]-a[0], b[1]-a[1])
                            for a, b in zip(positions, positions[1:])),
            "status": "static_swept_disk_only; dynamic traversal pending"}
    reference_route = routes["reference"]
    routes["pilot"] = {"waypoints": reference_route["waypoints"][:3],
                       "node_ids": reference_route["node_ids"][:3],
                       "length_m": 8.0,
                       "status": "diagnostic_only; exclude from all dataset splits"}
    certificate_path = output / "route-certificate.json"
    certificate = {"scene_id": config["scene_id"],
        "source_hashes": {str(config_path.resolve()): hashlib.sha256(source).hexdigest(),
                          **{str((ROOT / variant["path"]).resolve()): variant["sha256"]
                             for variant in variants.values()}},
        "routes": routes,
        "static_geometry": certificate,
        "status": "static_swept_disk_only; dynamic traversal pending"}
    certificate_path.write_text(json.dumps(certificate, ensure_ascii=False,
                                           indent=2) + "\n")
    certificate_sha = hashlib.sha256(certificate_path.read_bytes()).hexdigest()
    for session in config["sessions"]:
        role = session["role"]
        variant = variants[role]
        route_config = {"run_id": f"loop_house_{role}", "route_id": role,
            "certificate": str(certificate_path.resolve()),
            "certificate_sha256": certificate_sha,
            "world_path": str((ROOT / variant["path"]).resolve()),
            "world_sha256": variant["sha256"],
            "speed": session["speed_mps"],
            "record_seconds": int(routes[role]["length_m"] / session["speed_mps"] + 80),
            "sensor_mode": "robot RGB + wheel odometry; no onboard depth"}
        route_path = ROOT / "configs/scenarios" / f"loop-house-route-{role}.json"
        route_path.write_text(json.dumps(route_config, ensure_ascii=False,
                                         indent=2) + "\n")
        variant["route_config"] = str(route_path.relative_to(ROOT))
        if role == "reference":
            pilot_route = {**route_config, "run_id": "loop_house_route_pilot",
                           "route_id": "pilot", "speed": .12,
                           "record_seconds": 95,
                           "sensor_mode": "diagnostic RGB + odometry; exclude from dataset"}
            (ROOT / "configs/scenarios/loop-house-route-pilot.json").write_text(
                json.dumps(pilot_route, ensure_ascii=False, indent=2) + "\n")
    report = {"scene_id": config["scene_id"],
              "config_sha256": hashlib.sha256(source).hexdigest(),
              "world_variants": variants, "static_certificate": certificate["static_geometry"],
              "route_certificate": {"path": str(certificate_path.relative_to(ROOT)),
                                    "sha256": certificate_sha},
              "status": "static_geometry_only; Gazebo and dynamic route validation pending"}
    (output / "build-report.json").write_text(json.dumps(report, ensure_ascii=False,
                                                 indent=2) + "\n")
    return report


if __name__ == "__main__":
    result = build(ROOT / "configs/scenarios/loop-house-dataset-v1.json",
                   ROOT / "robot/ros1/uirs_youbot_sim/worlds/loop_house")
    print(json.dumps({"status": result["status"], "world_variants":
                      result["world_variants"], "edge_count":
                      len(result["static_certificate"]["edges"])},
                     ensure_ascii=False, indent=2))
