#!/usr/bin/env python3
"""Выбрать новые Bookstore-ракурсы после RGB-D и collision-скрининга."""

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
from scipy.ndimage import distance_transform_edt, label

from uirs.research.lab import hash_file


def select_views(comparison: Path, world: Path, config_path: Path, output: Path,
                 *, counts: tuple[int, ...] = (4, 3, 1),
                 min_margin_m: float = .5) -> dict:
    """Взять далеко разнесённые центры крупных статически проверенных компонент.

    Пересечение RGB-D допуска и дополнения расширенной collision-маски
    даёт кандидатов, но не сертификат движения youBot. В каждой компоненте
    первый центр имеет максимальный запас до границы, следующие максимизируют
    минимальное евклидово расстояние до уже выбранных. Это контроль
    пространственного разнообразия, не Next Best View. Четыре направления
    снимаются с каждого центра для оценки зависимости от ориентации.
    """
    with np.load(comparison, allow_pickle=False) as data:
        safe = data["rgbd_candidate"] & ~data["collision_inflated"]
        resolution = float(data["resolution_m"])
        x0, y0 = map(int, data["origin_xy_cell"])
    components, n_components = label(safe,
                                     structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
    sizes = np.bincount(components.ravel())[1:]
    ordered = np.argsort(-sizes, kind="stable")[:len(counts)] + 1
    if len(ordered) < len(counts) or any(sizes[index - 1] < count for index, count in zip(ordered, counts)):
        raise ValueError("Недостаточно статически допустимых клеток")
    margin = distance_transform_edt(safe) * resolution
    selected = []
    for component_rank, (component, budget) in enumerate(zip(ordered, counts), 1):
        cells = np.argwhere((components == component) & (margin >= min_margin_m))
        if len(cells) < budget:
            raise ValueError("В компоненте недостаточно центров с заданным запасом")
        choices = []
        for _ in range(budget):
            if not choices:
                score = margin[cells[:, 0], cells[:, 1]]
            else:
                distances = np.linalg.norm(cells[:, None, :] - np.asarray(choices)[None, :, :], axis=2)
                score = distances.min(axis=1) * resolution
            index = int(np.argmax(score))
            row, col = map(int, cells[index])
            choices.append((row, col))
            selected.append({"component_rank": component_rank, "cell": [row, col],
                             "xy_m": [(x0 + col + .5) * resolution,
                                      (y0 + row + .5) * resolution],
                             "clearance_in_screened_mask_m": float(margin[row, col])})
    world_hash = hash_file(world)
    views = []
    for index, item in enumerate(selected):
        x, y = item["xy_m"]
        for heading, yaw in enumerate((0., np.pi / 2, np.pi, 3 * np.pi / 2)):
            views.append({"id": f"candidate_{index:02d}_yaw{heading:02d}",
                          "pose": [x, y, 1.1, 0., .1, float(yaw)]})
    config = {"scene_id": "aws_bookstore_coverage_development",
              "world_path": str(world.resolve()), "world_sha256": world_hash,
              "model_paths": [str((world.parents[1] / "models").resolve())],
              "resource_paths": [str(world.parents[1].resolve())],
              "minimum_world_models": 139,
              "require_nonblank_rgbd": True,
              "width": 320, "height": 240, "horizontal_fov": 1.2217304764,
              "camera_xy_limit_m": 15, "camera_height_limit_m": 2,
              "views": views}
    report = {"selection": "RGB-D admissible AND NOT inflated collision surface",
              "physical_robot_traversal_verified": False,
              "min_margin_in_screened_mask_m": min_margin_m,
              "component_sizes": sorted(map(int, sizes), reverse=True),
              "selected": selected, "views": len(views),
              "world_sha256": world_hash}
    output.mkdir(parents=True, exist_ok=True)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    (output / "selection.json").write_text(json.dumps(report, indent=2) + "\n")
    fig, axis = plt.subplots(figsize=(8, 8))
    axis.imshow(safe, origin="lower", cmap="gray_r", interpolation="nearest")
    for index, item in enumerate(selected):
        row, col = item["cell"]
        axis.scatter([col], [row], c="red", marker="x")
        axis.text(col + .5, row + .5, str(index), fontsize=8)
    axis.set(title="Bookstore: новые кандидаты поз, не проверенные движением youBot",
             xlabel="Столбец сетки", ylabel="Строка сетки")
    fig.tight_layout()
    fig.savefig(output / "selected-candidates.png", dpi=140)
    plt.close(fig)
    return report


def main() -> None:
    """Сохранить воспроизводимый список поз до запуска Gazebo."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("world", type=Path)
    parser.add_argument("scene_config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(select_views(args.comparison, args.world,
                                  args.scene_config, args.output), indent=2))


if __name__ == "__main__":
    main()
