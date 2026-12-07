"""Геометрические контракты SDF-стенда Loop House."""

import json
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from uirs.research.loop_house_world import (build_world, certify_centerlines,
                                            corridor_polygon)

ROOT = Path(__file__).resolve().parents[1]


def config() -> dict:
    """Открыть проектную конфигурацию сцены."""
    return json.loads((ROOT / "configs/scenarios/loop-house-dataset-v1.json").read_text())


def test_all_edges_fit_robot_swept_disk() -> None:
    """Все линии осей имеют запас до стен для круглого footprint."""
    scene = config()
    proof = certify_centerlines(scene)
    assert len(proof["edges"]) == len(scene["undirected_physical_edges"])
    assert proof["swept_radius_m"] == pytest.approx(.775)
    polygon = corridor_polygon(scene)
    assert polygon.is_valid
    assert len(polygon.interiors) == 4


def test_world_variants_have_collision_walls_and_distinct_light() -> None:
    """Каждый SDF содержит пол, стены, визуальные повторы и свой свет."""
    scene = config()
    variants = {}
    for session in scene["sessions"]:
        root = ET.fromstring(build_world(scene, session["lighting"]))
        models = root.findall("./world/model")
        assert any(model.attrib["name"] == "floor" for model in models)
        assert sum(model.attrib["name"].startswith("wall_") for model in models) > 20
        panels = [model for model in models if model.attrib["name"].startswith("repeated_panel")]
        assert len(panels) == 4
        assert all(model.find("./link/collision") is None for model in panels)
        patterns = [model for model in models if model.attrib["name"].startswith("place_pattern")]
        assert len(patterns) == 20
        assert all(model.find("./link/collision") is None for model in patterns)
        posters = [model for model in models if model.attrib["name"].startswith("edge_poster")]
        assert len(posters) == 28
        assert all(model.find("./link/collision") is None for model in posters)
        variants[session["role"]] = ET.tostring(root.find("./world/scene"))
    assert len(set(variants.values())) == 4


def test_narrow_corridor_is_rejected() -> None:
    """Сужение ниже swept-radius должно остановить выпуск карты."""
    scene = config()
    scene["geometry"]["corridor_width_m"] = 1.2
    with pytest.raises(ValueError):
        certify_centerlines(scene)
