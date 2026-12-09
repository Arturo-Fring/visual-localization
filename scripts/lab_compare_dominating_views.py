#!/usr/bin/env python3
"""Сравнить Dominating Set по RGB-D перекрытию кадров одной reference-сессии."""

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
import networkx as nx
import numpy as np
from PIL import Image

from uirs.maps.rgbd_surfaces import RgbdView
from uirs.research.dominating_views import (
    dominating_views, pairwise_voxel_iou, visible_voxels,
)
from uirs.research.keyviews import greedy_landmark_cover


def surface_coverage(voxels: dict[str, set[tuple[int, int, int]]],
                     selected: list[str]) -> float:
    """Долю уникальных наблюдаемых reference-ячеек, покрытых кадрами S.

    Знаменатель — объединение только снятых reference-кадров, а не все
    поверхности помещения. Метрика не оценивает невидимые области.
    """
    universe = set().union(*voxels.values()) if voxels else set()
    if not universe:
        return 0.0
    return len(set().union(*(voxels[name] for name in selected))) / len(universe)


def load_views(capture: Path) -> list[RgbdView]:
    """Загрузить сенсорные RGB-D и явно привилегированные истинные позы.

    `evaluation` используется только для построения метрического графа
    перекрытия. Такой отбор нельзя назвать RGB-only методом.
    """
    camera = json.loads((capture / "camera.json").read_text())
    K = np.asarray(camera["K"], dtype=np.float64).reshape(3, 3)
    result = []
    for row in json.loads((capture / "observations.json").read_text()):
        pose = json.loads((capture / "evaluation" / f"{row['id']}.json").read_text())
        rgb = np.asarray(Image.open(capture / row["rgb"]).convert("RGB"))
        depth = np.load(capture / row["depth"])
        result.append(RgbdView(row["id"], rgb, depth, K,
                               np.asarray(pose["T_world_optical"], dtype=np.float64)))
    return result


def compare(capture: Path, output: Path, *, voxel_m: float = 0.3,
            pixel_stride: int = 4, thresholds: tuple[float, ...] = (0.03, 0.1, 0.2, 0.3)) -> dict:
    """Проверить размер доминирующего множества и покрытие при порогах IoU.

    Граф строится только по reference RGB-D и GT-позам. Покрытие означает
    наличие ребра IoU>threshold, а не успешную локализацию независимого
    query. Разные пороги меняют саму задачу, поэтому сравнение размеров
    карты сопровождается числом рёбер и изолированных кадров.
    """
    views = load_views(capture)
    if not views:
        raise ValueError("Нет reference-наблюдений")
    voxels = {view.name: visible_voxels(view, voxel_m=voxel_m,
                                        pixel_stride=pixel_stride) for view in views}
    names, scores = pairwise_voxel_iou(voxels)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "voxel_iou.npz", ids=np.asarray(names), iou=scores)
    rows = []
    for threshold in thresholds:
        graph = nx.Graph()
        graph.add_nodes_from(names)
        for i, first in enumerate(names):
            for j in range(i + 1, len(names)):
                if scores[i, j] > threshold:
                    graph.add_edge(first, names[j], iou=float(scores[i, j]))
        selected = dominating_views(graph)
        covered = set(selected) | {neighbor for name in selected for neighbor in graph.neighbors(name)}
        rows.append({"threshold": threshold, "edges": graph.number_of_edges(),
                     "isolated_views": sum(graph.degree(name) == 0 for name in names),
                     "selected": selected, "selected_count": len(selected),
                     "dominated_count": len(covered), "coverage_fraction": len(covered) / len(names),
                     "edge_data": [{"source": a, "target": b, "iou": data["iou"]}
                                   for a, b, data in graph.edges(data=True)]})
        budget = len(selected)
        baselines = {
            "dominating_set": selected,
            "maximum_surface_coverage": greedy_landmark_cover(voxels, budget),
            "uniform": [names[i] for i in np.linspace(0, len(names) - 1,
                                                       budget, dtype=int)],
        }
        for seed in range(5):
            baselines[f"random_seed_{seed}"] = sorted(
                np.random.default_rng(seed).choice(names, budget, replace=False).tolist())
        positions = {view.name: tuple(float(value) for value in
                                     view.T_world_optical[:2, 3]) for view in views}
        rows[-1]["equal_budget_baselines"] = {
            method: {"selected": ids,
                     "observed_surface_fraction": surface_coverage(voxels, ids),
                     "distinct_camera_xy": len({positions[name] for name in ids})}
            for method, ids in baselines.items()
        }
    result = {"capture": str(capture.resolve()), "ids": names,
              "voxel_m": voxel_m, "pixel_stride": pixel_stride,
              "voxel_counts": {name: len(voxels[name]) for name in names},
              "reference_only": True, "pose_source": "evaluation/GT map-authoring oracle",
              "rows": rows}
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    chosen = set(rows[0]["selected"])
    tile_width, tile_height = 160, 120
    columns = 4
    sheet = Image.new("RGB", (columns * tile_width,
                              ((len(names) + columns - 1) // columns) * (tile_height + 22)), "white")
    from PIL import ImageDraw
    draw = ImageDraw.Draw(sheet)
    by_name = {view.name: view for view in views}
    for index, name in enumerate(names):
        x = index % columns * tile_width
        y = index // columns * (tile_height + 22)
        tile = Image.fromarray(by_name[name].rgb).resize((tile_width, tile_height))
        sheet.paste(tile, (x, y + 22))
        draw.text((x + 3, y + 3), name, fill="black")
        draw.rectangle((x, y + 22, x + tile_width - 1, y + tile_height + 21),
                       outline="green" if name in chosen else "red", width=3)
    sheet.save(output / "selected-vs-excluded.png")
    fig, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(scores, cmap="viridis", vmin=0, vmax=max(0.3, float(scores.max())))
    axis.set_xticks(range(len(names)), labels=names, rotation=90, fontsize=6)
    axis.set_yticks(range(len(names)), labels=names, fontsize=6)
    axis.set(title="IoU наблюдаемых RGB-D вокселей", xlabel="Reference кадр", ylabel="Reference кадр")
    fig.colorbar(image, ax=axis, label="IoU")
    fig.tight_layout()
    fig.savefig(output / "voxel-iou.png", dpi=140)
    plt.close(fig)
    return result


def main() -> None:
    """Запустить сравнение на явном каталоге reference-съёмки."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--voxel-m", type=float, default=0.3)
    parser.add_argument("--pixel-stride", type=int, default=4)
    args = parser.parse_args()
    result = compare(args.capture, args.output, voxel_m=args.voxel_m,
                     pixel_stride=args.pixel_stride)
    for row in result["rows"]:
        print(row["threshold"], row["edges"], row["selected_count"], row["selected"])


if __name__ == "__main__":
    main()
