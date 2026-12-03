"""Сравнить сокращённые карты на трёх независимых последовательностях Small House.

Запуск: .lab/envs/cpu-geometry/bin/python examples/library/compare_reference_maps.py
Только сохранённые EigenPlaces-дескрипторы; запуск модели/Gazebo не нужен.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from uirs.workflows.map_selection_study import freeze_maps, evaluate_frozen_maps, predict_places


def load_split(name: str, features: Path, dataset: Path):
    """Проверить совпадение ID дескрипторов и независимой разметки сессии."""
    descriptors = np.load(features / f"{name}.npy")
    ids = json.loads((features / f"{name}.json").read_text())["ids"]
    labels = json.loads((dataset / "evaluation" / f"{name}.json").read_text())["labels"]
    if len(descriptors) != len(ids) or ids != [row["id"] for row in labels]:
        raise ValueError(f"Misaligned {name} split")
    return descriptors, ids, labels


def run(output: Path) -> list[dict]:
    """Зафиксировать выбор/настройку до чтения query и сохранить оценку."""
    features = ROOT / ".lab/features/house-sequences-v1/eigenplaces"
    dataset = ROOT / ".lab/datasets/house-sequences-v1"
    ref, ref_ids, ref_rows = load_split("reference", features, dataset)
    val, _, val_rows = load_split("validation", features, dataset)
    ref_labels = [row["place"] for row in ref_rows]
    val_labels = [row["place"] for row in val_rows]
    positions = np.array([[row["x"], row["y"]] for row in ref_rows])
    frozen = freeze_maps(ref, val, ref_labels, val_labels, positions)
    output.mkdir(parents=True, exist_ok=True)
    (output / "frozen-before-query.json").write_text(json.dumps([
        {"method": item.method, "budget": item.budget, "seed": item.seed,
         "selected_ids": [ref_ids[i] for i in item.indices],
         "threshold": item.threshold, "validation_accuracy": item.validation_accuracy}
        for item in frozen], ensure_ascii=False, indent=2) + "\n")

    query, _, query_rows = load_split("query", features, dataset)
    reports = evaluate_frozen_maps(frozen, ref, query, ref_labels,
                                   [row["place"] for row in query_rows])
    (output / "query-results.json").write_text(json.dumps(reports, ensure_ascii=False, indent=2) + "\n")
    inspected = [next(item for item in frozen if item.method == "full")]
    inspected.extend(next(item for item in frozen if item.method == method and item.budget == 24)
                     for method in ("uniform", "facility", "visual_diversity"))
    predictions = {}
    for item in inspected:
        predicted, confidence = predict_places(query, ref, ref_labels,
                                               item.indices, item.threshold)
        predictions[item.method] = [
            {"id": row["id"], "truth": row["place"], "prediction": place,
             "cosine_score": float(score)}
            for row, place, score in zip(query_rows, predicted, confidence)]
    (output / "query-diagnostics.json").write_text(json.dumps(predictions, ensure_ascii=False,
                                                                indent=2) + "\n")
    figure, axis = plt.subplots(figsize=(9, 5))
    for method in dict.fromkeys(row["method"] for row in reports if row["method"] != "full"):
        rows = [row for row in reports if row["method"] == method]
        budgets = sorted(set(row["budget"] for row in rows))
        mean = [np.mean([row["query_accuracy"] for row in rows if row["budget"] == budget])
                for budget in budgets]
        axis.plot(budgets, mean, marker="o", label=method)
    full_accuracy = next(row["query_accuracy"] for row in reports if row["method"] == "full")
    axis.axhline(full_accuracy, linestyle="--", color="black", label="full (143)")
    axis.set(xlabel="Число эталонов", ylabel="Точность на независимом query",
             title="Small House: сокращение визуальной карты (EigenPlaces)", ylim=(0, 1))
    axis.grid(alpha=.3)
    axis.legend(fontsize=8, ncol=2)
    figure.tight_layout()
    figure.savefig(output / "accuracy-vs-budget.png", dpi=150)
    plt.close(figure)
    figure, axes = plt.subplots(2, 3, figsize=(11, 7), sharex=True, sharey=True)
    for axis, method in zip(axes.flat, ("uniform", "random", "visual_diversity",
                                        "facility", "spatial_diversity", "combined")):
        choice = next(item for item in frozen if item.method == method and item.budget == 12)
        axis.scatter(positions[:, 0], positions[:, 1], s=10, c="lightgray")
        chosen = positions[choice.indices]
        yaw = np.array([ref_rows[i]["yaw"] for i in choice.indices])
        axis.quiver(chosen[:, 0], chosen[:, 1], np.cos(yaw), np.sin(yaw),
                   angles="xy", scale_units="xy", scale=3, color="tab:blue")
        axis.set_title(method)
        axis.set_aspect("equal", adjustable="box")
        axis.grid(alpha=.2)
    figure.suptitle("12 эталонов: позиции и направления камеры (только reference)")
    figure.tight_layout()
    figure.savefig(output / "selected-reference-views.png", dpi=150)
    plt.close(figure)
    return reports


if __name__ == "__main__":
    destination = ROOT / "docs/lab_evidence/2026-12-03/map-selection"
    for report in run(destination):
        print(f"{report['method']:19s} B={report['budget']:2d} seed={report['seed']} "
              f"val={report['validation_accuracy']:.3f} query={report['query_accuracy']:.3f} "
              f"unknown={report['unknown_recall']:.3f}")
