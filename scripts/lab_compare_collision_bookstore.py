#!/usr/bin/env python3
"""Сопоставить RGB-D кандидаты Bookstore с исходными collision-мешами."""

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
from scipy.ndimage import binary_dilation

from scripts.lab_partition_places import load_plan
from uirs.maps.collision_control import (collision_surface_cells,
                                         instances_from_expanded_sdf)


def compare(sdf: Path, source_root: Path, ply_dir: Path, plan_path: Path,
            output: Path, *, radius_m: float = .3) -> dict:
    """Сохранить сетки и измерить конфликт кандидатов с collision-поверхностью.

    Сравнение ограничено уже обследованным RGB-D прямоугольником. Клетки
    вне него не становятся свободными. Отсутствующие исходные mesh URI
    учитываются и не заменяются visual-геометрией.
    """
    instances = instances_from_expanded_sdf(sdf, source_root)
    missing = sorted({str(item.mesh_path) for item in instances
                      if not item.mesh_path.exists()})
    plan = load_plan(plan_path)
    cells = collision_surface_cells(instances, ply_dir, plan.resolution_m)
    collision = np.zeros_like(plan.admissible, dtype=bool)
    x0, y0 = plan.origin_xy_cell
    for x, y in cells:
        row, col = y - y0, x - x0
        if 0 <= row < collision.shape[0] and 0 <= col < collision.shape[1]:
            collision[row, col] = True
    reach = int(np.ceil(radius_m / plan.resolution_m))
    yy, xx = np.mgrid[-reach:reach + 1, -reach:reach + 1]
    disk = (xx * plan.resolution_m) ** 2 + (yy * plan.resolution_m) ** 2 <= radius_m ** 2 + 1e-12
    inflated = binary_dilation(collision, structure=disk)
    conflicts = plan.admissible & inflated
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "collision-comparison.npz",
                        rgbd_candidate=plan.admissible,
                        collision_surface=collision,
                        collision_inflated=inflated,
                        conflict=conflicts,
                        resolution_m=plan.resolution_m,
                        origin_xy_cell=plan.origin_xy_cell)
    report = {"sdf": str(sdf), "source_root": str(source_root),
              "collision_instances": len(instances),
              "existing_collision_instances": sum(item.mesh_path.exists() for item in instances),
              "unique_missing_meshes": missing,
              "coverage_complete": not missing,
              "collision_surface_cells_in_rgbd_bounds": int(collision.sum()),
              "rgbd_candidate_centres": int(plan.admissible.sum()),
              "candidate_conflicts_with_collision": int(conflicts.sum()),
              "candidate_conflict_fraction": float(conflicts.sum() / max(1, plan.admissible.sum())),
              "physical_transition_verified": False,
              "limitations": ["Поверхностная вокселизация, не полное тело робота",
                              "Один отсутствующий collision URI не заменяется visual-мешем",
                              "Не проверены динамика, пол и управление youBot"]}
    (output / "collision-comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    draw_comparison(plan, collision, conflicts, output / "collision-comparison.png")
    return report


def draw_comparison(plan, collision: np.ndarray, conflicts: np.ndarray, output: Path) -> None:
    """Показать сенсорные кандидаты, collision-клетки и их конфликты."""
    x0, y0 = plan.origin_xy_cell
    h, w = plan.state.shape
    extent = (x0 * plan.resolution_m, (x0 + w) * plan.resolution_m,
              y0 * plan.resolution_m, (y0 + h) * plan.resolution_m)
    image = np.zeros((h, w), dtype=np.uint8)
    image[plan.state == 1] = 1
    image[plan.state == 2] = 2
    image[plan.admissible] = 3
    image[collision] = 4
    image[conflicts] = 5
    from matplotlib.colors import ListedColormap
    colors = ListedColormap(["#d0d0d0", "#e4f4e3", "#333333",
                             "#2f75a7", "#d04735", "#f4cb31"])
    fig, axis = plt.subplots(figsize=(9, 8))
    axis.imshow(image, origin="lower", extent=extent, cmap=colors,
                interpolation="nearest", vmin=0, vmax=5)
    axis.set(title="Bookstore: RGB-D кандидаты и collision-контроль",
             xlabel="X мира, м", ylabel="Y мира, м")
    axis.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(output, dpi=140)
    plt.close(fig)


def main() -> None:
    """Выполнить сравнение по сохранённому развёрнутому SDF и PLY-кэшу."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sdf", type=Path)
    parser.add_argument("source_root", type=Path)
    parser.add_argument("ply_dir", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.sdf, args.source_root, args.ply_dir,
                             args.plan, args.output), indent=2))


if __name__ == "__main__":
    main()
