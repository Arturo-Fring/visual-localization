#!/usr/bin/env python3
"""Собрать запускаемый SDF-мир Clearpath Office из оригинального xacro.

Запускать внутри существующего ROS1 Noetic/Gazebo 11 контейнера.
Исходная сетка и текстуры не изменяются; результат хранится в `.lab`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / ".lab/sources/worlds/cpr_gazebo/cpr_office_gazebo"
OUTPUT = ROOT / ".lab/prepared/worlds"


def build(variant: str) -> Path:
    """Встроить неизменённую URDF-геометрию в исходный пустой мир.

    Относительная ссылка package:// заменяется абсолютной ссылкой на тот
    же исходный mesh, чтобы Gazebo нашёл текстуры рядом с DAE.
    """
    if variant not in {"office", "office_construction"}:
        raise ValueError("Неизвестный вариант Clearpath Office")
    xacro = SOURCE / "urdf" / f"{variant}_geometry.urdf.xacro"
    urdf = subprocess.run(["xacro", str(xacro)], capture_output=True,
                          text=True, check=True).stdout
    OUTPUT.mkdir(parents=True, exist_ok=True)
    urdf_path = OUTPUT / f"clearpath-{variant}.urdf"
    urdf_path.write_text(urdf)
    sdf = subprocess.run(["gz", "sdf", "-p", str(urdf_path)],
                         capture_output=True, text=True, check=True).stdout
    model = ET.fromstring(sdf).find("model")
    if model is None:
        raise ValueError("Конвертация URDF не создала модель")
    prefixes = ("package://cpr_office_gazebo/", "model://cpr_office_gazebo/")
    for uri in model.iter("uri"):
        prefix = next((item for item in prefixes if uri.text and uri.text.startswith(item)), None)
        if prefix:
            asset = SOURCE / uri.text[len(prefix):]
            if not asset.is_file():
                raise FileNotFoundError(asset)
            uri.text = asset.as_uri()
    world = ET.parse(SOURCE / "worlds/actually_empty_world.world")
    root = world.getroot()
    root.set("version", "1.6")
    target = root.find("world")
    if target is None:
        raise ValueError("Исходный Clearpath world не содержит world")
    # Снимок прежней симуляции не нужен для нового запуска и может
    # конфликтовать с динамическим появлением свободной камеры.
    for state in target.findall("state"):
        target.remove(state)
    target.append(model)
    path = OUTPUT / f"clearpath-{variant}.world"
    world.write(path, encoding="unicode", xml_declaration=True)
    (OUTPUT / f"clearpath-{variant}.json").write_text(json.dumps({
        "source_xacro": str(xacro), "source_world": str(SOURCE / "worlds/actually_empty_world.world"),
        "geometry_model": model.get("name"), "mesh_uris":
        sorted({uri.text for uri in model.iter("uri") if uri.text}),
    }, indent=2) + "\n")
    return path


def main() -> None:
    """Подготовить один из двух оригинальных вариантов офиса."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=["office", "office_construction"])
    args = parser.parse_args()
    print(build(args.variant))


if __name__ == "__main__":
    main()
