"""Причинное сопоставление короткой истории с участком эталонного маршрута."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RouteMatch:
    """Индекс последнего эталона, нормированная стоимость и направление."""

    reference_index: int
    cost: float
    direction: str


def _subsequence_cost(costs: np.ndarray, skip_penalty: float) -> tuple[int, float]:
    """Найти конец DTW-пути с произвольным началом в reference.

    D[0,j]=0 допускает любой начальный эталон. Переходы (i-1,j),
    (i-1,j-1), (i,j-1) разрешают остановку, обычный шаг и пропуск
    reference-кадра. К каждому пути прибавляется локальная стоимость;
    горизонтальный пропуск дополнительно штрафуется. Итог делится на
    число query-кадров W, а не на длину произвольного пути.
    """
    width = costs.shape[1]
    previous = np.zeros(width + 1)
    for row in costs:
        current = np.full(width + 1, np.inf)
        for j in range(1, width + 1):
            current[j] = row[j - 1] + min(previous[j], previous[j - 1],
                                          current[j - 1] + skip_penalty)
        previous = current
    end = int(np.argmin(previous[1:]))
    return end, float(previous[end + 1] / len(costs))


def match_route(history: np.ndarray, reference: np.ndarray, *,
                allow_reverse: bool = True, skip_penalty: float = .05) -> RouteMatch:
    """Найти конец совпадающего участка по cosine-distance без будущих кадров.

    history имеет W×D, reference — N×D. Строки L2-нормируются внутри.
    Вход содержит только уже наблюдённые кадры. Обратный ход проверяется
    обращением порядка reference; физический граф мест здесь отсутствует.
    Результат — индекс эталонного **изображения**, не метрическая поза.
    """
    query = np.array(history, dtype=float, copy=True)
    refs = np.array(reference, dtype=float, copy=True)
    if (query.ndim != 2 or refs.ndim != 2 or not len(query) or not len(refs)
            or query.shape[1] != refs.shape[1]
            or not np.isfinite(query).all() or not np.isfinite(refs).all()
            or np.any(np.linalg.norm(query, axis=1) < 1e-12)
            or np.any(np.linalg.norm(refs, axis=1) < 1e-12)
            or not np.isfinite(skip_penalty) or skip_penalty < 0):
        raise ValueError("Нужны конечные ненулевые дескрипторы W×D и N×D")
    query /= np.linalg.norm(query, axis=1, keepdims=True)
    refs /= np.linalg.norm(refs, axis=1, keepdims=True)
    costs = np.maximum(0., 1. - query @ refs.T)
    endpoint, cost = _subsequence_cost(costs, skip_penalty)
    best = RouteMatch(endpoint, cost, "forward")
    if allow_reverse:
        reverse_endpoint, reverse_cost = _subsequence_cost(costs[:, ::-1], skip_penalty)
        if reverse_cost < cost:
            best = RouteMatch(len(refs) - 1 - reverse_endpoint, reverse_cost, "reverse")
    return best
