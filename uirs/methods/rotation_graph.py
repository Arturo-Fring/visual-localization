"""Согласование ориентаций камер по относительным вращениям RGB-пар.

Для ребра i→j входное R_ji переводит координаты камеры i в камеру j.
Ищем R_i (камера→общая система), минимизируя сумму квадратов
||Log(R_jiᵀ R_jᵀ R_i)||². Первую камеру закрепляем в единице: абсолютная
ориентация без внешнего ориентира не наблюдаема. Положения здесь не ищутся.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def average_rotations(
    node_count: int, edges: Sequence[tuple[int, int, np.ndarray]],
) -> np.ndarray:
    """Вернуть матрицы камера→мир формы (N,3,3), закрепив R₀=I.

    Граф должен быть связным. Рёбра содержат измеренное R_ji; координаты
    камер и истинные позы алгоритму не передаются.
    """
    if type(node_count) is not int or node_count < 1:
        raise ValueError("node_count must be a positive integer")
    neighbors: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(node_count)]
    checked: list[tuple[int, int, np.ndarray]] = []
    for source, target, matrix in edges:
        matrix = np.asarray(matrix, dtype=float)
        if (type(source) is not int or type(target) is not int
                or source == target or not 0 <= source < node_count
                or not 0 <= target < node_count or matrix.shape != (3, 3)
                or not np.isfinite(matrix).all()
                or not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-3)
                or not np.isclose(np.linalg.det(matrix), 1, atol=1e-3)):
            raise ValueError("Invalid rotation edge")
        checked.append((source, target, matrix))
        neighbors[source].append((target, matrix))
        neighbors[target].append((source, matrix.T))

    initial: list[np.ndarray | None] = [None] * node_count
    initial[0] = np.eye(3)
    pending = deque([0])
    while pending:
        source = pending.popleft()
        assert initial[source] is not None
        for target, relative in neighbors[source]:
            if initial[target] is None:
                initial[target] = initial[source] @ relative.T
                pending.append(target)
    if any(value is None for value in initial):
        raise ValueError("Rotation graph must be connected")
    if node_count == 1:
        return np.eye(3)[None, ...]

    start = Rotation.from_matrix(np.stack(initial[1:])).as_rotvec().ravel()

    def residual(parameters: np.ndarray) -> np.ndarray:
        rotations = np.concatenate((np.eye(3)[None, ...],
            Rotation.from_rotvec(parameters.reshape(-1, 3)).as_matrix()))
        return np.concatenate([
            Rotation.from_matrix(relative.T @ rotations[target].T @ rotations[source]).as_rotvec()
            for source, target, relative in checked
        ])

    fit = least_squares(residual, start, loss="huber", f_scale=0.05,
                        max_nfev=300)
    return np.concatenate((np.eye(3)[None, ...],
        Rotation.from_rotvec(fit.x.reshape(-1, 3)).as_matrix()))
