"""Отбор эталонных изображений по признакам и геометрии только reference-набора."""

from __future__ import annotations

from typing import Literal
import numpy as np


SelectionMethod = Literal["uniform", "random", "visual_diversity", "facility",
                          "spatial_diversity", "combined"]


def select_place_balanced_views(descriptors: np.ndarray, places: list[str],
                                budget: int, method: str, *, seed: int = 0) -> list[int]:
    """Начать с одного reference-медоида каждого места и заполнить бюджет.

    Это контролирует покрытие мест при сравнении с Pair Margin, который
    также начинает с медоидов. `transition` надо исключить до вызова:
    разные физические рёбра не образуют одно топологическое место.
    """
    vectors = np.asarray(descriptors, dtype=float)
    labels = np.asarray(places)
    if (vectors.ndim != 2 or len(vectors) != len(labels)
            or not len(set(places)) <= budget <= len(vectors)
            or method not in ("uniform", "random", "visual_diversity", "facility")
            or not np.isfinite(vectors).all()):
        raise ValueError("Несогласованные reference-дескрипторы, места или бюджет")
    unit = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    selected = []
    for place in sorted(set(places)):
        indices = np.flatnonzero(labels == place)
        within = unit[indices] @ unit[indices].T
        selected.append(int(indices[np.argmax(within.mean(axis=0))]))
    order = (np.random.default_rng(seed).permutation(len(vectors)).tolist()
             if method == "random" else
             select_reference_views(vectors, len(vectors), method, seed=seed))
    selected.extend(index for index in order if index not in selected)
    return selected[:budget]


def select_pair_distinguishable(
    reference: np.ndarray, reference_places: list[str],
    development: np.ndarray, development_places: list[str], budget: int,
) -> list[int]:
    """Выбрать эталоны по различимости мест на отдельном development-наборе.

    Строки N×D и M×D нормируются. Для каждого development-кадра оценка
    места — максимальный cosine по его выбранным эталонам. Margin равен
    оценке истинного места минус максимум конкурирующих мест. Жадный
    шаг минимизирует средний по местам softplus(-margin/0.05), сохраняя
    одно исходное медоидное изображение на место. Порядок и бюджет
    фиксируются до обращения к независимому query; метки development
    являются обучающим сигналом, а не Ground Truth геометрии.
    """
    ref = np.asarray(reference, dtype=float)
    dev = np.asarray(development, dtype=float)
    labels = np.asarray(reference_places)
    truth = np.asarray(development_places)
    if (ref.ndim != 2 or dev.ndim != 2 or ref.shape[1] != dev.shape[1]
            or len(labels) != len(ref) or len(truth) != len(dev)
            or not np.isfinite(ref).all() or not np.isfinite(dev).all()
            or np.any(np.linalg.norm(ref, axis=1) < 1e-12)
            or np.any(np.linalg.norm(dev, axis=1) < 1e-12)):
        raise ValueError("Несогласованные дескрипторы или метки")
    places = sorted(set(labels))
    if set(truth) - set(places) or not 2 <= len(places) <= budget <= len(ref):
        raise ValueError("Недопустимые метки development или бюджет")
    unit_ref = ref / np.linalg.norm(ref, axis=1, keepdims=True)
    unit_dev = dev / np.linalg.norm(dev, axis=1, keepdims=True)
    similarity = unit_dev @ unit_ref.T
    selected = []
    for place in places:
        indices = np.flatnonzero(labels == place)
        within = unit_ref[indices] @ unit_ref[indices].T
        selected.append(int(indices[np.argmax(within.mean(axis=0))]))

    def loss(chosen: list[int]) -> float:
        """Усреднить гладкий штраф ошибки попарного различения мест."""
        scores = np.stack([similarity[:, [i for i in chosen if labels[i] == place]].max(axis=1)
                           for place in places], axis=1)
        penalties = []
        for place_index, place in enumerate(places):
            rows = truth == place
            if not rows.any():
                continue
            rival = np.max(np.delete(scores[rows], place_index, axis=1), axis=1)
            margin = scores[rows, place_index] - rival
            penalties.append(np.logaddexp(0, -margin / .05).mean())
        return float(np.mean(penalties))

    while len(selected) < budget:
        remaining = (i for i in range(len(ref)) if i not in selected)
        best = min(remaining, key=lambda i: (loss([*selected, i]), i))
        selected.append(best)
    return selected


def select_reference_views(
    descriptors: np.ndarray, budget: int, method: SelectionMethod, *,
    positions_xy: np.ndarray | None = None, weights: np.ndarray | None = None,
    seed: int = 0,
) -> list[int]:
    """Выбрать B индексов, пользуясь только N×D reference-дескрипторами.

    Строки дескрипторов нормируются. `visual_diversity` максимизирует
    минимальное косинусное расстояние до уже выбранных кадров; `facility`
    жадно максимизирует ∑ᵢ wᵢ max_{j∈S} cos(dᵢ,dⱼ), то есть представительность
    самих reference-наблюдений. `spatial_diversity` использует N×2 позиции
    карты в метрах; это привилегированный способ формирования карты, не
    допустимый как вход RGB-only локализатора. `combined` усредняет
    нормированные визуальные и пространственные расстояния. Качество
    изображения отдельно не задаёт полезность для локализации.
    """
    array = np.asarray(descriptors, dtype=float)
    if (array.ndim != 2 or not 1 <= budget <= len(array)
            or not np.isfinite(array).all()
            or np.any(np.linalg.norm(array, axis=1) < 1e-12)):
        raise ValueError("Invalid descriptors or budget")
    unit = array / np.linalg.norm(array, axis=1, keepdims=True)
    similarity = np.clip(unit @ unit.T, -1, 1)
    visual_distance = np.maximum(0, 1 - similarity)
    n = len(unit)
    if method == "uniform":
        return np.linspace(0, n - 1, budget, dtype=int).tolist()
    if method == "random":
        return sorted(np.random.default_rng(seed).choice(n, budget, replace=False).tolist())
    if method not in ("visual_diversity", "facility", "spatial_diversity", "combined"):
        raise ValueError("Unknown selection method")
    if method in ("spatial_diversity", "combined"):
        positions = np.asarray(positions_xy, dtype=float)
        if positions.shape != (n, 2) or not np.isfinite(positions).all():
            raise ValueError("Spatial selection requires N×2 reference positions")
        spatial = np.linalg.norm(positions[:, None] - positions[None], axis=2)
        maximum = float(np.max(spatial))
        spatial /= maximum if maximum > 0 else 1
    if method == "facility":
        importance = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
        if importance.shape != (n,) or not np.isfinite(importance).all() or np.any(importance < 0):
            raise ValueError("Weights must be nonnegative and aligned")
        coverage = np.full(n, -1.0)
        selected = []
        for _ in range(budget):
            best = max((i for i in range(n) if i not in selected),
                       key=lambda i: (float(np.sum(importance *
                                                  (np.maximum(coverage, similarity[:, i]) - coverage))), -i))
            selected.append(best)
            coverage = np.maximum(coverage, similarity[:, best])
        return selected
    distance = (visual_distance if method == "visual_diversity" else spatial
                if method == "spatial_diversity" else
                0.5 * (visual_distance / max(float(visual_distance.max()), 1e-12) + spatial))
    # Первый медоид минимизирует среднее расстояние до reference; далее
    # farthest-first обеспечивает разнообразие при фиксированном бюджете.
    selected = [int(np.argmin(np.mean(distance, axis=0)))]
    while len(selected) < budget:
        nearest = np.min(distance[:, selected], axis=1)
        nearest[selected] = -1
        selected.append(int(np.argmax(nearest)))
    return selected
