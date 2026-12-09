"""Проверки сохранения исходной геометрии при подготовке старого SDF."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import xml.etree.ElementTree as ET


def test_removes_only_saved_state(tmp_path: Path) -> None:
    """Исходный мир не меняется, а модель и URI остаются в производной копии."""
    path = Path(__file__).resolve().parents[1] / "scripts/lab_prepare_legacy_world.py"
    spec = importlib.util.spec_from_file_location("legacy_world", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    source = tmp_path / "source.world"
    source.write_text("<sdf><world name='demo'><model name='chair'><link name='a'/></model>"
                      "<state world_name='demo'><sim_time>5 0</sim_time></state></world></sdf>")
    original = source.read_bytes()
    output = tmp_path / "prepared.world"
    result = module.prepare(source, output)
    assert result["removed_state_elements"] == 1
    assert source.read_bytes() == original
    world = ET.parse(output).getroot().find("world")
    assert world is not None
    assert world.find("state") is None
    assert world.find("model").get("name") == "chair"
