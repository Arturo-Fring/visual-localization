#!/usr/bin/env python3
"""Удалить сохранённое состояние симулятора из копии исходного мира Gazebo."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET


def prepare(source: Path, destination: Path) -> dict:
    """Оставить геометрию мира, убрав только прошлые позы и часы `state`.

    Старые SDF могут содержать тысячи ссылок на динамическое состояние
    моделей. Оно не является геометрией сцены и способно мешать новому
    запуску. Исходный файл сохраняется без изменений; SHA фиксируется.
    """
    tree = ET.parse(source)
    world = tree.getroot().find("world")
    if world is None:
        raise ValueError("В SDF отсутствует world")
    states = world.findall("state")
    for state in states:
        world.remove(state)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tree.write(destination, encoding="unicode", xml_declaration=True)
    result = {"source": str(source.resolve()),
              "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "prepared": str(destination.resolve()),
              "prepared_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
              "removed_state_elements": len(states)}
    destination.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    """Подготовить копию мира по явным путям командной строки."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.destination), indent=2))


if __name__ == "__main__":
    main()
