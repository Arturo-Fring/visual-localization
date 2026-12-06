"""Сравнить отказ по нулю и квантили на одних VPR scores Small House."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from uirs.methods.open_set import (apply_rejection, calibrate_known_threshold,
                                   prediction_sets)
from uirs.workflows.sequence_localization import node_scores


def load(model: str, split: str) -> tuple[np.ndarray, list[dict]]:
    """Сверить ID кэшированных дескрипторов с внешней оценочной разметкой."""
    folder = ROOT / ".lab/features/house-sequences-v1" / model
    vectors = np.load(folder / f"{split}.npy")
    ids = json.loads((folder / f"{split}.json").read_text())["ids"]
    labels = json.loads((ROOT / ".lab/datasets/house-sequences-v1/evaluation" /
                         f"{split}.json").read_text())["labels"]
    if ids != [row["id"] for row in labels] or len(vectors) != len(ids):
        raise ValueError(f"Несогласованные ID {model}/{split}")
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True), labels


def rejection_metrics(guesses: list[str], truth: list[str]) -> dict:
    """Разделить риск ошибочного принятия и цену отказа известному месту."""
    predicted, actual = np.asarray(guesses), np.asarray(truth)
    known, accepted = actual != "unknown", predicted != "unknown"
    return {"known_accuracy_with_rejection": float(np.mean(predicted[known] == actual[known])),
            "known_rejected": int(np.sum(known & ~accepted)),
            "unknown_rejected": int(np.sum(~known & ~accepted)),
            "unknown_total": int(np.sum(~known)),
            "coverage": float(np.mean(accepted)),
            "accepted_error_rate": float(np.mean(predicted[accepted] != actual[accepted]))
            if accepted.any() else None}


def distance_to_known_area(row: dict, areas: list[dict]) -> float:
    """Найти расстояние от GT XY до ближайшего известного прямоугольника, м."""
    x, y = float(row["x"]), float(row["y"])
    distances = []
    for area in areas:
        xmin, ymin, xmax, ymax = area["bounds_xy"]
        distances.append(float(np.hypot(max(xmin - x, 0, x - xmax),
                                        max(ymin - y, 0, y - ymax))))
    return min(distances)


def evaluate_model(model: str) -> dict:
    """Калибровать на known validation; query читать только после фиксации порогов."""
    reference, reference_rows = load(model, "reference")
    validation, validation_rows = load(model, "validation")
    places = sorted(set(row["place"] for row in reference_rows))
    reference_places = [row["place"] for row in reference_rows]
    val_place_scores = node_scores(validation @ reference.T, reference_places, places)
    val_maximum = val_place_scores.max(axis=1)
    if any(row["place"] not in places for row in validation_rows):
        raise ValueError("Калибровка требует только известные места")
    fractions = (0, .01, .05, .1, .2, .4)
    thresholds = {str(fraction): calibrate_known_threshold(val_maximum, fraction)
                  for fraction in fractions}
    # Исторический grid-поиск выбирал τ=0 при tie на known-only validation.
    thresholds["historical_zero"] = 0.0
    query, query_rows = load(model, "query")
    truth = [row["place"] for row in query_rows]
    scores = node_scores(query @ reference.T, reference_places, places)
    maximum = scores.max(axis=1)
    winners = np.asarray(places)[scores.argmax(axis=1)].tolist()
    rules = {name: {"threshold": threshold,
                    **rejection_metrics(apply_rejection(winners, maximum, threshold), truth)}
             for name, threshold in thresholds.items()}
    sets, set_threshold = prediction_sets(val_place_scores,
        [row["place"] for row in validation_rows], scores, places, .05)
    known = np.asarray(truth) != "unknown"
    areas = json.loads((ROOT / "configs/scenarios/house-topology-v1.json").read_text())["areas"]
    unknown_distances = [distance_to_known_area(row, areas)
                         for row in query_rows if row["place"] == "unknown"]
    unknown_scores = maximum[~known]
    boundary = np.asarray(unknown_distances) <= .25
    return {"model": model, "reference_count": len(reference),
            "validation_count": len(validation), "query_count": len(query),
            "known_query_count": int(known.sum()), "rules": rules,
            "prediction_set": {"threshold": set_threshold,
                "known_true_place_in_set": float(np.mean([
                    label in choices for label, choices in zip(truth, sets)
                    if label != "unknown"])),
                "unknown_empty_set": int(sum(not choices for label, choices in zip(truth, sets)
                                             if label == "unknown")),
                "mean_size": float(np.mean([len(choices) for choices in sets])),
                "size_histogram": {str(size): sum(len(choices) == size for choices in sets)
                                   for size in range(len(places) + 1)}},
            "unknown_boundary_25cm": {"boundary_count": int(boundary.sum()),
                "interior_count": int((~boundary).sum()),
                "boundary_rejected_at_q05": int(np.sum(
                    unknown_scores[boundary] < thresholds["0.05"])),
                "interior_rejected_at_q05": int(np.sum(
                    unknown_scores[~boundary] < thresholds["0.05"]))},
            "unknown_distance_to_known_area_m": unknown_distances}


def run() -> list[dict]:
    """Сохранить численный отчёт и кривую риск–покрытие из кэшированных данных."""
    rows = [evaluate_model(model) for model in ("cosplace", "eigenplaces")]
    evidence = ROOT / "docs/lab_evidence/2026-12-07"
    (evidence / "open-set-c1.json").write_text(json.dumps(rows, ensure_ascii=False,
                                                        indent=2, allow_nan=False) + "\n")
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for axis, row in zip(axes, rows):
        rules = [row["rules"][str(value)] for value in (0, .01, .05, .1, .2, .4)]
        axis.plot([rule["coverage"] for rule in rules],
                  [rule["accepted_error_rate"] for rule in rules], "o-")
        for fraction, rule in zip((0, .01, .05, .1, .2, .4), rules):
            axis.annotate(str(fraction), (rule["coverage"], rule["accepted_error_rate"]),
                          fontsize=7)
        axis.set(title=row["model"], xlabel="Доля принятых кадров",
                 ylabel="Ошибка среди принятых", xlim=(0, 1.02))
        axis.grid(alpha=.25)
    figure.tight_layout()
    figure.savefig(evidence / "open-set-c1.png", dpi=150)
    plt.close(figure)
    return rows


if __name__ == "__main__":
    for row in run():
        print(row["model"], row["rules"], row["prediction_set"])
