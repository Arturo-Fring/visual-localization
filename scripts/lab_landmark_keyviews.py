#!/usr/bin/env python3
"""Сравнить отбор Keyviews по ID ориентиров сохранённой SfM-модели.

Пример: .lab/envs/cpu-geometry/bin/python scripts/lab_landmark_keyviews.py
  --reconstruction .lab/queue/house-dense-pycolmap/attempt-1796067611487531036/artifacts
  --rgb configs/scenarios/house-camera-dense-geometry-rgb.json
  --output docs/lab_evidence/2026-12-02/landmark-keyviews
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uirs.methods.multiview import image_identity
from uirs.research.keyviews import greedy_landmark_cover, landmark_coverage
from uirs.research.lab import hash_file, write_json


def load_tracks(reconstruction_dir: Path, rows: list[dict]) -> dict[str, set[int]]:
    """Вернуть реальные ID SfM-точек каждого зарегистрированного кадра."""
    import pycolmap

    model = pycolmap.Reconstruction(str(reconstruction_dir / "models" / "0"))
    paths = [row["rgb"] for row in rows]
    ids = [row["id"] for row in rows]
    tracks = {}
    for image in model.images.values():
        ident = image_identity(image.name, reconstruction_dir / "images", paths, ids)
        tracks[ident] = {point.point3D_id for point in image.points2D
                         if point.has_point3D()}
    return tracks


def evaluate_selection(
    reference_tracks: dict[str, set[int]], query_tracks: dict[str, set[int]],
    selected: list[str],
) -> dict:
    """Оценить доступность ориентиров и лучший геометрический сосед query.

    Пересечение ID точек — оракульная верхняя оценка поддержки matching,
    поскольку реальный алгоритм не знает соответствия до поиска.
    """
    covered = set().union(*(reference_tracks[name] for name in selected)) if selected else set()
    query = {}
    for name, points in query_tracks.items():
        intersections = {view: len(points & reference_tracks[view]) for view in selected}
        query[name] = {
            "visible_landmarks": len(points),
            "covered_landmarks": len(points & covered),
            "best_shared_landmarks": max(intersections.values(), default=0),
            "best_reference": max(intersections, key=intersections.get) if intersections else None,
        }
    return {
        "selected": selected,
        "reference_landmark_coverage": landmark_coverage(reference_tracks, selected),
        "reference_landmark_coverage_two_views": landmark_coverage(
            reference_tracks, selected, required_views=2),
        "query": query,
        "mean_query_coverage": sum(v["covered_landmarks"] / v["visible_landmarks"]
                                   for v in query.values() if v["visible_landmarks"])
        / max(1, sum(bool(v["visible_landmarks"]) for v in query.values())),
        "mean_best_shared": sum(v["best_shared_landmarks"] for v in query.values())
        / max(1, len(query)),
    }


def main() -> None:
    """Прочитать сохранённую SfM-модель и записать сравнение бюджетов."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reconstruction", type=Path, required=True)
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads(args.rgb.read_text(encoding="utf-8"))
    tracks = load_tracks(args.reconstruction, rows)
    # Колонка c3 не участвует в выборе эталонов; это отдельные RGB-позиции.
    reference = {name: points for name, points in tracks.items() if not name.endswith("_c3")}
    query = {name: points for name, points in tracks.items() if name.endswith("_c3")}
    if not reference or not query:
        raise ValueError("Expected registered reference and c3 query views")
    results = []
    for budget in (4, 8, 12, 16, 24):
        for method, selected in (
            ("unique_landmarks", greedy_landmark_cover(reference, budget)),
            ("two_view_landmarks", greedy_landmark_cover(reference, budget, saturation=2)),
            ("uniform_order", sorted(reference)[::max(1, len(reference) // budget)][:budget]),
        ):
            results.append({"budget": budget, "method": method,
                            **evaluate_selection(reference, query, selected)})
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "landmark-tracks.json", {
        "schema_version": 1,
        "reconstruction_points_sha256": hash_file(args.reconstruction / "models" / "0" / "points3D.bin"),
        "rgb_manifest_sha256": hash_file(args.rgb),
        "tracks_by_view": {name: sorted(points) for name, points in sorted(tracks.items())},
    })
    write_json(args.output / "results.json", {
        "schema_version": 1,
        "reference_ids": sorted(reference), "query_ids": sorted(query),
        "limitation": "SfM was reconstructed using all 32 frames; query landmark IDs are oracle evaluation data, not independent localization results.",
        "results": results,
    })
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for method in ("unique_landmarks", "two_view_landmarks", "uniform_order"):
        series = [row for row in results if row["method"] == method]
        budgets = [row["budget"] for row in series]
        axes[0].plot(budgets, [row["reference_landmark_coverage"] for row in series],
                     marker="o", label=method)
        axes[1].plot(budgets, [row["mean_query_coverage"] for row in series],
                     marker="o", label=method)
    axes[0].set_title("Reference: unique 3D landmarks")
    axes[1].set_title("Held-out column: oracle landmark support")
    for axis in axes:
        axis.set(xlabel="Selected images", ylabel="Fraction", ylim=(0, 1.05))
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.savefig(args.output / "coverage.png", dpi=140)
    plt.close(fig)
    print(json.dumps({"reference": len(reference), "query": len(query),
                      "landmarks": len(set().union(*tracks.values())),
                      "results": len(results)}))


if __name__ == "__main__":
    main()
