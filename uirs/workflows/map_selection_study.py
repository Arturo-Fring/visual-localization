"""Честное сравнение сокращённых визуальных карт на раздельных сессиях."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
import numpy as np

from uirs.research.view_selection import select_reference_views


@dataclass(frozen=True)
class FrozenMap:
    """Зафиксированные до query индексы эталонов и порог отказа."""

    method: str
    budget: int
    seed: int
    indices: list[int]
    threshold: float
    validation_accuracy: float
    selection_seconds: float


def predict_places(query: np.ndarray, reference: np.ndarray, labels: list[str],
                   indices: list[int], threshold: float) -> tuple[list[str], np.ndarray]:
    """Ранжировать места по максимуму cosine score выбранных эталонов.

    Подаются только дескрипторы наблюдений. Ни истинная позиция query,
    ни граф маршрута, ни глубина в оценку не входят. Порог задаётся на
    validation; значения ниже порога превращаются в `unknown`.
    """
    if not indices or len(labels) != len(reference) or query.shape[1] != reference.shape[1]:
        raise ValueError("Incompatible descriptor matrices or labels")
    scores = query @ reference[indices].T
    winners = np.argmax(scores, axis=1)
    maximum = scores[np.arange(len(query)), winners]
    guesses = [labels[indices[i]] if value >= threshold else "unknown"
               for i, value in zip(winners, maximum)]
    return guesses, maximum


def freeze_maps(reference: np.ndarray, validation: np.ndarray,
                reference_labels: list[str], validation_labels: list[str],
                positions_xy: np.ndarray, budgets: tuple[int, ...] = (12, 24, 48)) -> list[FrozenMap]:
    """Выбрать карты по reference и пороги по validation до доступа к query.

    Точность validation выбирает порог из заранее фиксированной сетки.
    `spatial_diversity`/`combined` читают только метрические reference-позы
    при создании карты; сравнение с чисто визуальными способами помечается.
    """
    if len(reference) != len(reference_labels) or len(validation) != len(validation_labels):
        raise ValueError("Labels and descriptors are misaligned")
    configurations = []
    for budget in (*budgets, len(reference)):
        methods = (("full", (0,)),) if budget == len(reference) else (
            ("uniform", (0,)), ("random", (0, 1, 2, 3, 4)),
                              ("visual_diversity", (0,)), ("facility", (0,)),
                              ("spatial_diversity", (0,)), ("combined", (0,)))
        for method, seeds in methods:
            for seed in seeds:
                start = perf_counter()
                indices = (list(range(len(reference))) if method == "full" else
                           select_reference_views(reference, budget, method,
                                                  positions_xy=positions_xy, seed=seed))
                elapsed = perf_counter() - start
                best = None
                for threshold in np.arange(0.0, 0.96, 0.04):
                    predicted, _ = predict_places(validation, reference, reference_labels,
                                                  indices, float(threshold))
                    accuracy = float(np.mean(np.array(predicted) == validation_labels))
                    candidate = (accuracy, -float(threshold))
                    if best is None or candidate > best[0]:
                        best = (candidate, float(threshold), accuracy)
                assert best is not None
                configurations.append(FrozenMap(method, budget, seed, indices,
                                                best[1], best[2], elapsed))
    return configurations


def evaluate_frozen_maps(configurations: list[FrozenMap], reference: np.ndarray,
                         query: np.ndarray, reference_labels: list[str],
                         query_labels: list[str]) -> list[dict]:
    """Оценить ранее замороженные карты на независимом query один раз."""
    reports = []
    for config in configurations:
        start = perf_counter()
        predicted, confidence = predict_places(query, reference, reference_labels,
                                               config.indices, config.threshold)
        elapsed = perf_counter() - start
        known = np.array(query_labels) != "unknown"
        predicted_array = np.array(predicted)
        labels_in_map = set(reference_labels[i] for i in config.indices)
        reports.append({
            "method": config.method, "budget": config.budget, "seed": config.seed,
            "threshold": config.threshold, "validation_accuracy": config.validation_accuracy,
            "query_accuracy": float(np.mean(predicted_array == query_labels)),
            "known_accuracy": float(np.mean(predicted_array[known] == np.array(query_labels)[known])) if known.any() else None,
            "unknown_recall": float(np.mean(predicted_array[~known] == "unknown")) if (~known).any() else None,
            "places_covered": len(labels_in_map), "map_bytes": int(reference[config.indices].nbytes),
            "selection_seconds": config.selection_seconds,
            "query_seconds": elapsed,
            "mean_similarity": float(np.mean(confidence)),
        })
    return reports
