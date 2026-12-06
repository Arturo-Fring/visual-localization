"""Метрики виртуальной глубины для проверки карты на отложенных видах."""

from __future__ import annotations

import numpy as np


def compare_depth(predicted_m: np.ndarray, measured_m: np.ndarray,
                  tolerance_m: float = 0.15) -> dict[str, float | int]:
    """Сравнить оптическую Z-глубину двух H×W массивов в метрах.

    Метрики условны на валидной глубине датчика. `false_front` означает,
    что карта рисует поверхность ближе измеренной более чем на допуск;
    `behind` — дальше. Пропуски не трактуются как свободное пространство.
    Допуск включает шум глубины и ошибку позы в режиме oracle-камеры.
    """
    if (predicted_m.shape != measured_m.shape or predicted_m.ndim != 2
            or tolerance_m < 0):
        raise ValueError("Ожидаются совпадающие H×W глубины и неотрицательный допуск")
    measured = np.isfinite(measured_m) & (measured_m > 0)
    rendered = np.isfinite(predicted_m) & (predicted_m > 0)
    joint = measured & rendered
    count = int(measured.sum())
    error = predicted_m[joint] - measured_m[joint]
    return {
        "measured_pixels": count,
        "rendered_pixels": int(rendered.sum()),
        "joint_pixels": int(joint.sum()),
        "coverage_of_measured": float(joint.sum() / count) if count else 0.0,
        "mae_m": float(np.abs(error).mean()) if len(error) else float("nan"),
        "false_front_fraction": float((error < -tolerance_m).sum() / count) if count else 0.0,
        "behind_fraction": float((error > tolerance_m).sum() / count) if count else 0.0,
        "agree_fraction": float((np.abs(error) <= tolerance_m).sum() / count) if count else 0.0,
        "hole_fraction": float((measured & ~rendered).sum() / count) if count else 0.0,
    }
