#!/usr/bin/env python3
"""Показать сверху расположение моделей исходного SDF и позы камер."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def model_centres(world: Path) -> list[tuple[str, float, float]]:
    """Прочитать XY центров верхнеуровневых моделей и include в метрах мира.

    Центры не описывают габарит и свободное пространство. Схема служит
    обзором состава мира, но не навигационной или occupancy-картой.
    """
    root = ET.parse(world).getroot()
    scene = root.find("world")
    if scene is None:
        raise ValueError("В SDF отсутствует world")
    rows = []
    for element in scene:
        if element.tag not in {"model", "include"}:
            continue
        raw = element.findtext("pose") or element.findtext("include/pose")
        if raw is None and element.tag == "model":
            raw = "0 0 0 0 0 0"
        if raw is None:
            continue
        values = raw.split()
        if len(values) < 2:
            continue
        name = element.get("name") or element.findtext("name") or element.findtext("uri") or "model"
        rows.append((name, float(values[0]), float(values[1])))
    return rows


def draw_layout(world: Path, camera_config: Path, output: Path) -> dict:
    """Сохранить PNG и JSON с центрами моделей и запрошенными позами камер."""
    centres = model_centres(world)
    config = json.loads(camera_config.read_text())
    fig, axis = plt.subplots(figsize=(8, 7))
    if centres:
        axis.scatter([row[1] for row in centres], [row[2] for row in centres],
                     s=12, c="#667788", alpha=0.55, label="Центры моделей")
    for view in config["views"]:
        x, y, _, _, _, yaw = view["pose"]
        axis.arrow(x, y, 0.6 * math.cos(yaw), 0.6 * math.sin(yaw),
                   width=0.025, color="#c3262f", length_includes_head=True)
    axis.set(title=f"{config['scene_id']}: позиции объектов и направления камеры",
             xlabel="X мира, м", ylabel="Y мира, м")
    axis.set_aspect("equal", adjustable="datalim")
    axis.grid(alpha=0.25)
    if centres:
        axis.legend(loc="best")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=140)
    plt.close(fig)
    data = {"world": str(world.resolve()), "model_centres":
            [{"name": name, "x_m": x, "y_m": y} for name, x, y in centres],
            "camera_poses": config["views"],
            "limitation": "Centres only; no footprint or free-space inference"}
    output.with_suffix(".json").write_text(json.dumps(data, indent=2) + "\n")
    return data


def main() -> None:
    """Построить обзор выбранного мира из конфигурации съёмки."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("camera_config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = json.loads(args.camera_config.read_text())
    result = draw_layout(Path(config["world_path"]), args.camera_config, args.output)
    print(len(result["model_centres"]), "model centres")


if __name__ == "__main__":
    main()
