"""Проверить проект следующего Gazebo-набора и нарисовать физический граф."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from uirs.research.dataset_design import inspect_dataset_design


def run(config_path: Path, output: Path) -> dict:
    """Сохранить проверяемый отчёт и схему заданных переходов без Gazebo."""
    config = json.loads(config_path.read_text())
    report = inspect_dataset_design(config)
    output.mkdir(parents=True, exist_ok=True)
    (output / "design-check.json").write_text(json.dumps(report, ensure_ascii=False,
                                                   indent=2) + "\n")
    nodes = config["nodes"]
    fig, axis = plt.subplots(figsize=(8, 6))
    for a, b in config["undirected_physical_edges"]:
        ax, ay = nodes[a]
        bx, by = nodes[b]
        axis.plot([ax, bx], [ay, by], color="#777", linewidth=8,
                  solid_capstyle="round", alpha=.35)
        axis.plot([ax, bx], [ay, by], color="#555", linewidth=1)
    for name, (x, y) in nodes.items():
        color = "#d95f02" if name.startswith("U") else "#1b9e77"
        axis.scatter(x, y, color=color, s=90, zorder=3)
        axis.text(x + .15, y + .15, name, fontsize=9)
    axis.set(aspect="equal", xlabel="x, м", ylabel="y, м",
             title="Проект физического графа: циклы и ветви")
    axis.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output / "physical-graph.png", dpi=150)
    plt.close(fig)
    return report


if __name__ == "__main__":
    print(json.dumps(run(ROOT / "configs/scenarios/loop-house-dataset-v1.json",
                         ROOT / "docs/lab_evidence/2026-12-07/loop-house-design"),
                     ensure_ascii=False, indent=2))
