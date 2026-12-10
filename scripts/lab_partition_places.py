#!/usr/bin/env python3
"""Сравнить автоматические геометрические области и группы наблюдений."""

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
from matplotlib.colors import ListedColormap
import numpy as np

from uirs.maps.free_space import FreeSpacePlan
from uirs.maps.place_partition import (boundary_graph, clearance_partition,
                                       normalized_cut)


def load_plan(path: Path) -> FreeSpacePlan:
    """Загрузить сохранённую 2D-карту без обращения к исходной съёмке."""
    with np.load(path, allow_pickle=False) as data:
        return FreeSpacePlan(float(data["resolution_m"]),
                             tuple(map(int, data["origin_xy_cell"])),
                             data["state"], data["admissible"])


def partition_plan(path: Path, output: Path, *, clearance_m: float = .75,
                   min_core_cells: int = 10) -> dict:
    """Сохранить области, локальные маски, кандидаты рёбер и план."""
    plan = load_plan(path)
    partition = clearance_partition(plan, core_clearance_m=clearance_m,
                                    min_core_cells=min_core_cells)
    graph = boundary_graph(partition.labels, plan.resolution_m)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "regions.npz", labels=partition.labels,
                        core_labels=partition.core_labels,
                        clearance_m=partition.clearance_m,
                        state=plan.state, resolution_m=plan.resolution_m,
                        origin_xy_cell=plan.origin_xy_cell)
    regions = []
    for region_id in sorted(graph):
        cells = np.argwhere(partition.labels == region_id)
        xy = np.asarray([plan.world_xy(int(r), int(c)) for r, c in cells])
        regions.append({"id": region_id, "cells": len(cells),
                        "area_m2": len(cells) * plan.resolution_m ** 2,
                        "center_xy_m": xy.mean(axis=0).tolist(),
                        "bbox_xy_m": [xy.min(axis=0).tolist(), xy.max(axis=0).tolist()],
                        "has_clearance_core": bool(np.any(partition.core_labels == region_id))})
    edges = [{"source": a, "target": b, **data}
             for a, b, data in graph.edges(data=True)]
    report = {"input": str(path), "core_clearance_m": clearance_m,
              "min_core_cells": min_core_cells,
              "source": "sensor RGB-D occupancy + evaluation GT poses",
              "physical_transitions_verified": False,
              "regions": regions, "candidate_edges": edges,
              "region_count": len(regions), "boundary_count": len(edges),
              "unseeded_fragments": sum(not row["has_clearance_core"] for row in regions)}
    (output / "regions.json").write_text(json.dumps(report, indent=2) + "\n")
    draw_plan(plan, partition.labels, graph, output / "regions.png")
    return report


def draw_plan(plan: FreeSpacePlan, labels: np.ndarray, graph, output: Path) -> None:
    """Показать узлы и гипотезы смежности поверх исходной карты."""
    x0, y0 = plan.origin_xy_cell
    height, width = labels.shape
    extent = (x0 * plan.resolution_m, (x0 + width) * plan.resolution_m,
              y0 * plan.resolution_m, (y0 + height) * plan.resolution_m)
    fig, axis = plt.subplots(figsize=(9, 8))
    axis.imshow(plan.state, origin="lower", extent=extent,
                cmap=ListedColormap(["#d0d0d0", "#e9eee9", "#303030"]),
                interpolation="nearest", vmin=0, vmax=2)
    visible = np.ma.masked_where(labels == 0, labels)
    axis.imshow(visible, origin="lower", extent=extent, cmap="tab20",
                interpolation="nearest", alpha=.62)
    centers = {}
    for region_id in graph:
        cells = np.argwhere(labels == region_id)
        centers[region_id] = np.mean([plan.world_xy(int(r), int(c)) for r, c in cells], axis=0)
    contacts = []
    for row in range(height):
        for col in range(width):
            a = labels[row, col]
            if a == 0:
                continue
            for rr, cc in ((row + 1, col), (row, col + 1)):
                if rr < height and cc < width and labels[rr, cc] > 0 and labels[rr, cc] != a:
                    first = np.asarray(plan.world_xy(row, col))
                    second = np.asarray(plan.world_xy(rr, cc))
                    contacts.append((first + second) / 2)
    if contacts:
        points = np.asarray(contacts)
        axis.scatter(points[:, 0], points[:, 1], s=10, c="#d40000",
                     label="Кандидатный контакт областей")
    for region_id, xy in centers.items():
        axis.text(*xy, str(region_id), ha="center", va="center", fontsize=8,
                  bbox={"facecolor": "white", "alpha": .8, "edgecolor": "none"})
    axis.set(title="Гипотезы геометрических областей и контактов",
             xlabel="X мира, м", ylabel="Y мира, м")
    axis.set_aspect("equal", adjustable="box")
    if contacts:
        axis.legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    fig.savefig(output, dpi=140)
    plt.close(fig)


def partition_observations(path: Path, output: Path) -> dict:
    """Применить recursive Ncut к сохранённому графу RGB-D перекрытия."""
    with np.load(path, allow_pickle=False) as data:
        ids = data["ids"].tolist()
        weight = data["iou"].copy()
    output.mkdir(parents=True, exist_ok=True)
    cases = []
    for threshold in (.2, .35, .5):
        labels, cuts = normalized_cut(weight, threshold=threshold)
        cases.append({"threshold": threshold, "groups": [
            {"id": int(group), "observation_ids": [ids[i] for i in np.flatnonzero(labels == group)]}
            for group in np.unique(labels)], "accepted_ncuts": cuts})
    result = {"source": "reference RGB-D IoU + evaluation GT poses",
              "input": str(path), "weight": "pairwise observed voxel IoU",
              "n_observations": len(ids), "cases": cases,
              "note": "Группы наблюдений не являются физическими областями или переходами"}
    (output / "observation-partitions.json").write_text(json.dumps(result, indent=2) + "\n")
    labels, _ = normalized_cut(weight, threshold=.35)
    order = np.lexsort((np.arange(len(ids)), labels))
    fig, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(weight[np.ix_(order, order)], cmap="viridis", vmin=0)
    axis.set_xticks(range(len(ids)), labels=[ids[i] for i in order], rotation=90, fontsize=6)
    axis.set_yticks(range(len(ids)), labels=[ids[i] for i in order], fontsize=6)
    for boundary in np.flatnonzero(np.diff(labels[order])):
        axis.axhline(boundary + .5, color="white", linewidth=1)
        axis.axvline(boundary + .5, color="white", linewidth=1)
    axis.set(title="RGB-D IoU и группы Ncut (τ=0,35)", xlabel="Наблюдение", ylabel="Наблюдение")
    fig.colorbar(image, ax=axis, label="IoU")
    fig.tight_layout()
    fig.savefig(output / "observation-partitions.png", dpi=140)
    plt.close(fig)
    return result


def main() -> None:
    """Запустить независимые варианты разбиения сохранённых карт."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--overlap", type=Path)
    args = parser.parse_args()
    report = partition_plan(args.plan, args.output)
    if args.overlap:
        report["observation_partition"] = partition_observations(args.overlap, args.output)
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ("regions", "candidate_edges", "observation_partition")}, indent=2))


if __name__ == "__main__":
    main()
