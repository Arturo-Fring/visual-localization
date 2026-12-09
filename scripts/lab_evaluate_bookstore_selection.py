#!/usr/bin/env python3
"""Оценить фиксированные reference-подмножества на независимом Bookstore query."""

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

from uirs.evaluation.place_retrieval import reference_subset_report


def load_features(directory: Path, role: str) -> tuple[np.ndarray, list[str]]:
    """Проверить согласование строк дескрипторов с непрозрачными ID кадров."""
    vectors = np.load(directory / f"{role}.npy")
    ids = json.loads((directory / f"{role}.json").read_text())["ids"]
    if len(vectors) != len(ids):
        raise ValueError(f"Не совпадают строки {role} и ID")
    return vectors, ids


def evaluate(features: dict[str, Path], labels_path: Path,
             selections_path: Path, output: Path) -> dict:
    """Применить заранее сохранённые наборы к одному и тому же query.

    Наборы `selections_path` зафиксированы до чтения query. Здесь
    используются только оценки cosine, без изменения выбора или порогов.
    `evaluation/labels.json` не передаётся моделям извлечения признаков.
    """
    selections = json.loads(selections_path.read_text())
    labels = json.loads(labels_path.read_text())
    result = {"selection_source": str(selections_path.resolve()),
              "labels_source": str(labels_path.resolve()), "models": {}}
    for model, directory in features.items():
        ref, ref_ids = load_features(directory, "reference")
        query, query_ids = load_features(directory, "query")
        ref_places = [labels[name]["place"] for name in ref_ids]
        query_places = [labels[name]["place"] for name in query_ids]
        source_to_index = {labels[name]["source_id"]: index
                           for index, name in enumerate(ref_ids)}
        rows = []
        for item in selections["rows"]:
            for method, baseline in item["equal_budget_baselines"].items():
                selected = [source_to_index[name] for name in baseline["selected"]]
                report = reference_subset_report(ref, ref_places, query,
                                                 query_places, query_ids, selected)
                rows.append({"threshold": item["threshold"], "method": method,
                             "selected_source_ids": baseline["selected"],
                             "selected_opaque_ids": [ref_ids[i] for i in selected],
                             "topk": report["topk"],
                             "represented_places": report["represented_places"],
                             "missing_reference_places": report["missing_reference_places"],
                             "reference_per_place": report["reference_per_place"],
                             "confusion": report["confusion"],
                             "observed_surface_fraction": baseline["observed_surface_fraction"]})
        full = reference_subset_report(ref, ref_places, query, query_places,
                                       query_ids, list(range(len(ref))))
        result["models"][model] = {"features": str(directory.resolve()),
                                    "full": full, "equal_budget": rows}
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    draw_comparison(result, output / "top1-vs-budget.png")
    return result


def draw_comparison(result: dict, output: Path) -> None:
    """Показать Top-1 по методу и размеру карты, не подбирая победителя."""
    fig, axis = plt.subplots(figsize=(8, 5))
    colors = {"dominating_set": "#b62222", "maximum_surface_coverage": "#2877ad",
              "uniform": "#22873e"}
    for model, data in result["models"].items():
        for method, color in colors.items():
            rows = [row for row in data["equal_budget"] if row["method"] == method]
            axis.plot([len(row["selected_source_ids"]) for row in rows],
                      [row["topk"]["1"] for row in rows], marker="o",
                      linestyle="-" if model == "cosplace" else "--",
                      color=color, label=f"{model} · {method}")
        axis.axhline(data["full"]["topk"]["1"], color="black",
                     linestyle="-" if model == "cosplace" else "--",
                     alpha=.45, label=f"{model} · все 16")
    axis.set(xlabel="Число reference-кадров", ylabel="Top-1 на независимом query",
             title="Bookstore: сокращение эталонной карты", ylim=(0, 1.05))
    axis.grid(alpha=.25)
    axis.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(output, dpi=140)
    plt.close(fig)


def main() -> None:
    """Сравнить сохранённые CosPlace и EigenPlaces дескрипторы."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=ROOT / ".lab/features/aws-bookstore-v1")
    parser.add_argument("--labels", type=Path,
                        default=ROOT / ".lab/evaluation/aws-bookstore-v1/labels.json")
    parser.add_argument("--selections", type=Path, default=ROOT /
                        "docs/lab_evidence/2026-12-10/scenes/aws-bookstore-reference/dominating-views/results.json")
    parser.add_argument("--output", type=Path, default=ROOT /
                        "docs/lab_evidence/2026-12-10/scenes/aws-bookstore-selection-query")
    args = parser.parse_args()
    result = evaluate({name: args.features / name for name in ("cosplace", "eigenplaces")},
                      args.labels, args.selections, args.output)
    for model, data in result["models"].items():
        print(model, "full", data["full"]["topk"]["1"])
        for row in data["equal_budget"]:
            if row["threshold"] == .03 and row["method"] in (
                    "dominating_set", "maximum_surface_coverage", "uniform"):
                print(row["method"], row["topk"]["1"], row["missing_reference_places"])


if __name__ == "__main__":
    main()
