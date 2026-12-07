"""Контракты независимых планов съёмки Loop House."""

import json
import hashlib
from pathlib import Path

from uirs.research.loop_house_dataset import camera_session

ROOT = Path(__file__).resolve().parents[1]


def test_sessions_have_distinct_ids_and_labelled_transitions() -> None:
    """Разные роли не разделяют ID и содержат переходные наблюдения."""
    config = json.loads((ROOT / "configs/scenarios/loop-house-dataset-v1.json").read_text())
    groups = [camera_session(config, session, ROOT / "world.world", "abc")
              for session in config["sessions"]]
    assert len(set(view["id"] for group in groups for view in group["views"])) == sum(
        len(group["views"]) for group in groups)
    assert all(any(view["planned_place"] == "transition" for view in group["views"])
               for group in groups)
    assert not any(view["planned_place"] == "Utest" for group in groups[:-1]
                   for view in group["views"])
    assert all(0.7 <= view["pose"][2] <= 1.2 for group in groups
               for view in group["views"])


def test_generated_configs_match_worlds_and_route_certificate() -> None:
    """Зафиксированные входы запуска совпадают с опубликованными SHA."""
    folder = ROOT / "robot/ros1/uirs_youbot_sim/worlds/loop_house"
    report = json.loads((folder / "build-report.json").read_text())
    proof = folder / "route-certificate.json"
    assert hashlib.sha256(proof.read_bytes()).hexdigest() == report["route_certificate"]["sha256"]
    for role, variant in report["world_variants"].items():
        world = ROOT / variant["path"]
        assert hashlib.sha256(world.read_bytes()).hexdigest() == variant["sha256"]
        camera = json.loads((ROOT / variant["camera_config"]).read_text())
        route = json.loads((ROOT / variant["route_config"]).read_text())
        assert camera["world_sha256"] == route["world_sha256"] == variant["sha256"]
        assert camera["session_role"] == route["route_id"] == role
