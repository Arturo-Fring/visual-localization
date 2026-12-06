"""Простые правила отказа и множества кандидатов для VPR-поиска."""

from __future__ import annotations

import numpy as np


def calibrate_known_threshold(known_scores: np.ndarray, lower_fraction: float) -> float:
    """Взять нижнюю квантиль максимального cosine score известной validation.

    Scores безразмерны; lower_fraction∈[0,1]. При принятии score≥τ
    это задаёт эмпирическую долю отказов на калибровочной сессии,
    но не гарантирует такую же долю на другой траектории.
    """
    values = np.asarray(known_scores, dtype=float)
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("Нужен непустой конечный вектор scores")
    if not 0 <= lower_fraction <= 1:
        raise ValueError("Доля должна быть между 0 и 1")
    return float(np.quantile(values, lower_fraction))


def apply_rejection(predicted: list[str], maximum: np.ndarray,
                    threshold: float) -> list[str]:
    """Назначить unknown, когда максимальное сходство меньше порога."""
    scores = np.asarray(maximum)
    if len(predicted) != len(scores) or scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Предсказания и конечные scores должны совпадать")
    return [label if score >= threshold else "unknown"
            for label, score in zip(predicted, scores)]


def prediction_sets(calibration: np.ndarray, true_places: list[str],
                    query: np.ndarray, names: list[str],
                    lower_fraction: float) -> tuple[list[list[str]], float]:
    """Вернуть места с per-place cosine ≥ квантиля истинных validation-мест.

    calibration: N×P, query: M×P, столбцы соответствуют names.
    Эмпирический порог по известным validation не является формальной
    conformal-гарантией: последовательные наблюдения зависимы, а unknown
    может оказаться визуально похожим на известные места.
    """
    cal = np.asarray(calibration, dtype=float)
    test = np.asarray(query, dtype=float)
    if (cal.ndim != 2 or test.ndim != 2 or cal.shape[1] != len(names)
            or test.shape[1] != len(names) or len(cal) != len(true_places)
            or len(set(names)) != len(names) or not np.isfinite(cal).all()
            or not np.isfinite(test).all() or any(name not in names for name in true_places)):
        raise ValueError("Матрицы scores, имена мест и validation-разметка не согласованы")
    column = {name: index for index, name in enumerate(names)}
    true_scores = cal[np.arange(len(cal)), [column[name] for name in true_places]]
    threshold = calibrate_known_threshold(true_scores, lower_fraction)
    sets = [[name for name, score in zip(names, row) if score >= threshold]
            for row in test]
    return sets, threshold
