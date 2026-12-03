"""Отбор эталонных изображений по признакам и геометрии только reference-набора."""

from __future__ import annotations

from typing import Literal
import numpy as np


SelectionMethod = Literal["uniform", "random", "visual_diversity", "facility",
                          "spatial_diversity", "combined"]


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
