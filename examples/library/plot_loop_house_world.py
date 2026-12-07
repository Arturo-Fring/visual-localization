"""Показать геометрию, маршруты и визуально похожие места Loop House."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from uirs.research.loop_house_world import corridor_polygon


def plot(config_path: Path, destination: Path) -> None:
    """Нарисовать план XY в метрах; это схема SDF, не скриншот Gazebo."""
    config = json.loads(config_path.read_text())
    shape = corridor_polygon(config)
    fig, axis = plt.subplots(figsize=(11, 8))
    polygons = list(shape.geoms) if hasattr(shape, "geoms") else [shape]
    for polygon in polygons:
        x, y = polygon.exterior.xy
        axis.fill(x, y, color="#e9e9e9", edgecolor="#333333", linewidth=2)
        for hole in polygon.interiors:
            hx, hy = hole.xy
            axis.fill(hx, hy, color="white", edgecolor="#333333", linewidth=2)
    nodes = config["nodes"]
    for a, b in config["undirected_physical_edges"]:
        line = np.asarray([nodes[a], nodes[b]])
        axis.plot(line[:, 0], line[:, 1], "--", color="#999999", linewidth=.8)
    for name, point in nodes.items():
        color = "#d95f02" if name.startswith("U") else "#1b9e77"
        axis.scatter(*point, s=55, color=color, zorder=3)
        axis.annotate(name, point, xytext=(5, 5), textcoords="offset points")
    for pair in config["geometry"]["repeated_visual_pairs"]:
        for name in pair:
            axis.add_patch(plt.Circle(nodes[name], .35, fill=False, color="#7570b3",
                                      linewidth=2))
    axis.set(xlabel="X, м", ylabel="Y, м", title="Loop House: коридоры, физические связи, похожие места")
    axis.set_aspect("equal")
    axis.grid(alpha=.2)
    fig.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot(ROOT / "configs/scenarios/loop-house-dataset-v1.json",
         ROOT / "docs/lab_evidence/2026-12-07/loop-house-build/plan.png")
