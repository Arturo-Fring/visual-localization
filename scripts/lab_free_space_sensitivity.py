#!/usr/bin/env python3
"""Измерить чувствительность RGB-D допуска к низким препятствиям и свидетельствам."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from uirs.maps.free_space import candidate_reachability_graph, plan_from_occupancy
from uirs.maps.occupancy import OccupancyGrid


def compare(paths: list[Path], output: Path) -> dict:
    """Сравнить одинаковую 3D-карту при разных высотах и числе свободных уровней.

    Низкая полоса z≥0,05 м захватывает нижний воксель 0,25 м; это
    повышает чувствительность к низким коллизиям, но также может принять
    сам пол за препятствие. Требование трёх уровней проверяет полноту
    свободного свидетельства, а не физическую высоту робота.
    """
    rows = []
    book_plans = None
    for path in paths:
        grid = OccupancyGrid.load(path)
        cases = []
        plans = []
        for z_min, free_levels in ((.2, 1), (.05, 1), (.2, 3), (.05, 3)):
            plan = plan_from_occupancy(grid, z_min_m=z_min,
                                       min_free_levels=free_levels)
            graph = candidate_reachability_graph(plan)
            cases.append({"z_min_m": z_min, "min_free_levels": free_levels,
                          "candidate_cells": graph.number_of_nodes(),
                          "candidate_edges": graph.number_of_edges()})
            plans.append(plan)
        rows.append({"scene": path.parents[1].name, "occupancy": str(path),
                     "voxel_m": grid.voxel_m, "cases": cases})
        if path.parents[1].name == "aws-bookstore-reference":
            book_plans = plans
    output.mkdir(parents=True, exist_ok=True)
    result = {"mode": "sensitivity_of_sensor_occupancy_not_collision_ground_truth",
              "scenes": rows}
    (output / "sensitivity.json").write_text(json.dumps(result, indent=2) + "\n")
    if book_plans:
        bookstore = next(row for row in rows if row["scene"] == "aws-bookstore-reference")
        fig, axes = plt.subplots(1, 4, figsize=(15, 4))
        for axis, plan, case in zip(axes, book_plans, bookstore["cases"]):
            axis.imshow(plan.admissible, origin="lower", cmap="gray_r", vmin=0, vmax=1)
            axis.set_title(f"z≥{case['z_min_m']} м, уровней≥{case['min_free_levels']}\n"
                           f"{case['candidate_cells']} центров", fontsize=9)
            axis.set_xticks([])
            axis.set_yticks([])
        fig.suptitle("Bookstore: чувствительность RGB-D кандидатов")
        fig.tight_layout()
        fig.savefig(output / "bookstore-sensitivity.png", dpi=140)
        plt.close(fig)
    return result


def main() -> None:
    """Запустить сравнение на сохранённых occupancy3d.npz."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("occupancy", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(compare(args.occupancy, args.output), indent=2))


if __name__ == "__main__":
    main()
