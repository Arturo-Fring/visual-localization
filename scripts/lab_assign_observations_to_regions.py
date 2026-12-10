#!/usr/bin/env python3
"""Проверить привязку reference-камер к автоматически найденным областям."""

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

from scripts.lab_partition_places import load_plan
from uirs.maps.place_partition import assign_positions_to_regions


def assign(capture: Path, plan_path: Path, regions_path: Path,
           output: Path, *, max_distance_m: float = .5,
           collision_path: Path | None = None) -> dict:
    """Сохранить расстояния камер до областей без принудительного назначения.

    Истинные позы reference используются только при построении карты.
    Никакие query-кадры и метки query здесь не загружаются.
    """
    plan = load_plan(plan_path)
    with np.load(regions_path, allow_pickle=False) as data:
        labels = data["labels"]
    observations = json.loads((capture / "observations.json").read_text())
    rows = []
    for item in observations:
        pose = json.loads((capture / "evaluation" / f"{item['id']}.json").read_text())
        x, y, _, _, _, yaw = pose["actual_xyz_rpy"]
        rows.append({"id": item["id"], "xy_m": [x, y], "yaw_rad": yaw})
    points = np.asarray([row["xy_m"] for row in rows])
    assigned, distances = assign_positions_to_regions(
        plan, labels, points, max_distance_m=max_distance_m)
    for row, region, distance in zip(rows, assigned, distances):
        row["region_id"] = int(region) if region else None
        row["nearest_region_distance_m"] = float(distance)
    if collision_path is not None:
        with np.load(collision_path, allow_pickle=False) as data:
            collision = data["collision_inflated"]
            origin = tuple(map(int, data["origin_xy_cell"]))
            resolution = float(data["resolution_m"])
        if collision.shape != labels.shape or origin != plan.origin_xy_cell or resolution != plan.resolution_m:
            raise ValueError("Collision-маска не согласована с планом")
        for row in rows:
            x, y = row["xy_m"]
            col = int(np.floor(x / resolution)) - origin[0]
            grid_row = int(np.floor(y / resolution)) - origin[1]
            row["robot_footprint_collision_conflict"] = bool(
                0 <= grid_row < collision.shape[0]
                and 0 <= col < collision.shape[1]
                and collision[grid_row, col])
    result = {"source": "reference capture evaluation GT poses",
              "max_distance_m": max_distance_m,
              "assigned": int(np.count_nonzero(assigned)),
              "unassigned": int(np.count_nonzero(assigned == 0)),
              "rows": rows}
    output.mkdir(parents=True, exist_ok=True)
    (output / "observation-assignment.json").write_text(json.dumps(result, indent=2) + "\n")
    x0, y0 = plan.origin_xy_cell
    h, w = labels.shape
    extent = (x0 * plan.resolution_m, (x0 + w) * plan.resolution_m,
              y0 * plan.resolution_m, (y0 + h) * plan.resolution_m)
    fig, axis = plt.subplots(figsize=(8, 8))
    axis.imshow(np.ma.masked_where(labels == 0, labels), origin="lower",
                extent=extent, cmap="tab20", interpolation="nearest")
    for row in rows:
        x, y = row["xy_m"]
        color = "#00792c" if row["region_id"] else "#cf2020"
        axis.arrow(x, y, .35 * np.cos(row["yaw_rad"]),
                   .35 * np.sin(row["yaw_rad"]), color=color,
                   width=.018, length_includes_head=True)
        axis.text(x + .1, y + .1, row["id"].split("_yaw")[0], fontsize=6)
        if row.get("robot_footprint_collision_conflict", False):
            axis.scatter([x], [y], marker="x", color="black", s=45)
    axis.set(title="Reference: зелёный — область, красный — unknown, × — collision-контроль",
             xlabel="X мира, м", ylabel="Y мира, м")
    axis.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(output / "observation-assignment.png", dpi=140)
    plt.close(fig)
    return result


def main() -> None:
    """Проверить одну сохранённую reference-съёмку и геометрические области."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("regions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--collision", type=Path)
    args = parser.parse_args()
    result = assign(args.capture, args.plan, args.regions, args.output,
                    collision_path=args.collision)
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
