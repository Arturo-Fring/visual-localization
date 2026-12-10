"""Выбор следующей позы камеры по уже открытым поверхностным наблюдениям."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal
import numpy as np


Policy = Literal["uniform", "random", "poisson", "nbv", "fisher"]


@dataclass(frozen=True)
class CandidatePose:
    """Доступный дискретный вид: ID и T_world_optical, без RGB/depth."""

    view_id: str
    T_world_optical: np.ndarray

    @property
    def center_world(self) -> np.ndarray:
        """Центр оптической камеры в мировой системе, в метрах."""
        return self.T_world_optical[:3, 3]


def surface_cells(points_world: np.ndarray, voxel_m: float) -> set[tuple[int, int, int]]:
    """Квантизовать N×3 метрические точки в уникальные пространственные клетки."""
    if voxel_m <= 0:
        raise ValueError("voxel_m must be positive")
    points = np.asarray(points_world, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite N×3 points")
    return {tuple(row) for row in np.floor(points / voxel_m).astype(np.int32)}


def projected_points(points_world: np.ndarray, pose: CandidatePose, K: np.ndarray,
                     width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Спроецировать известные 3D-точки и оставить ближайшую в каждом пикселе.

    Возвращаются N_visible×3 координаты в оптической системе и индексы
    исходных точек. Пиксельный z-buffer учитывает окклюзию **известными**
    поверхностями; неизвестное препятствие таким образом не предсказывается.
    """
    if width <= 0 or height <= 0:
        raise ValueError("Invalid image dimensions")
    points = np.asarray(points_world, dtype=float)
    if not len(points):
        return np.empty((0, 3)), np.empty(0, dtype=int)
    transform = np.linalg.inv(pose.T_world_optical)
    camera = points @ transform[:3, :3].T + transform[:3, 3]
    z = camera[:, 2]
    projected = camera @ K.T
    safe = np.where(z > .1, projected[:, 2], 1)
    u = np.rint(projected[:, 0] / safe).astype(int)
    v = np.rint(projected[:, 1] / safe).astype(int)
    valid = (np.isfinite(camera).all(axis=1) & (z > .1) &
             (u >= 0) & (u < width) & (v >= 0) & (v < height))
    indices = np.flatnonzero(valid)
    pixel = v[valid] * width + u[valid]
    order = np.lexsort((z[valid], pixel))
    _, first = np.unique(pixel[order], return_index=True)
    chosen = indices[order[first]]
    return camera[chosen], chosen


def pose_information(points_camera: np.ndarray, K: np.ndarray,
                     sigma_px: float = 1.0) -> float:
    """Лог-детерминант Fisher-информации переноса камеры из известных точек.

    Для p=(x/z,y/z) якобиан по переносу оптической камеры имеет строки
    (fx/z, 0, -fx*x/z²) и (0, fy/z, -fy*y/z²). F=ΣJᵀJ/σ² при независимом
    гауссовом шуме пикселей. Возвращается log det(I+F), без единиц.
    При координатах в метрах подразумевается prior-ковариация Σ₀=1 м²·I:
    безразмерная величина — log det(I+Σ₀F), а сама F имеет единицы м⁻².
    Это обусловленность **только переноса** и только уже видимых точек;
    угол, окклюзии неизвестных поверхностей и выгода для VPR не учтены.
    """
    points = np.asarray(points_camera, dtype=float)
    if sigma_px <= 0 or points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Invalid Fisher input")
    if not len(points):
        return 0.0
    x, y, z = points.T
    jacobian = np.zeros((len(points), 2, 3))
    jacobian[:, 0, 0] = K[0, 0] / z
    jacobian[:, 0, 2] = -K[0, 0] * x / z**2
    jacobian[:, 1, 1] = K[1, 1] / z
    jacobian[:, 1, 2] = -K[1, 1] * y / z**2
    matrix = np.einsum("nij,nik->jk", jacobian, jacobian) / sigma_px**2
    return float(np.linalg.slogdet(np.eye(3) + matrix)[1])


def candidate_scores(points_world: np.ndarray, poses: Mapping[str, CandidatePose],
                     K: np.ndarray, width: int, height: int,
                     policy: Policy) -> dict[str, float]:
    """Оценить доступные позы без чтения их потенциальных RGB/depth.

    NBV здесь — ограниченный прокси: доля неизвестных пикселей умножается
    на долю уже известных, чтобы не выбрать полностью оторванный вид.
    Это не полноценный expected information gain: вероятности будущих
    поверхностей неизвестны. Fisher оценивает перенос по известным точкам.
    """
    if policy not in ("nbv", "fisher"):
        raise ValueError("Candidate scores require adaptive policy")
    result = {}
    for view_id, pose in poses.items():
        visible, _ = projected_points(points_world, pose, K, width, height)
        fraction = len(visible) / (width * height)
        result[view_id] = (fraction * (1 - fraction) if policy == "nbv"
                           else pose_information(visible, K))
    return result


def replay_plan(
    poses: Mapping[str, CandidatePose], initial: list[str], budget: int,
    reveal: Callable[[str], np.ndarray], K: np.ndarray, width: int, height: int,
    policy: Policy, *, voxel_m: float = 0.15, seed: int = 0,
    poisson_radius_m: float = 0.6,
    max_distance_m: float | None = None, max_time_s: float | None = None,
    travel_speed_m_s: float = 0.3, capture_time_s: float = 2.0,
    decision_time_s: float = 0.0,
) -> list[dict]:
    """Выбрать виды последовательно и раскрыть наблюдение только после выбора.

    `reveal(id)` вызывается лишь для уже принятого вида и возвращает N×3
    мировые точки. Кандидат хранит только ID и позу; если позы взяты из
    симулятора, опыт должен быть помечен как oracle. Начальные виды входят
    в бюджет. Возвращаются порядок, прогнозный score и фактический прирост
    уникальных клеток; окончательное покрытие полного пула считает оценщик.
    Дополнительные ограничения обрывают маршрут до исчерпания `budget`.
    Время шага = расстояние по прямой / скорость + съёмка + решение.
    Это оптимистичная стоимость перемещения камеры, а не проверенный
    путь робота по физическому графу. Начальный вид также стоит время.
    """
    if (budget < len(initial) or budget > len(poses) or not initial
            or len(initial) != len(set(initial)) or set(initial) - poses.keys()
            or voxel_m <= 0 or poisson_radius_m <= 0
            or travel_speed_m_s <= 0 or capture_time_s < 0 or decision_time_s < 0
            or max_distance_m is not None and max_distance_m < 0
            or max_time_s is not None and max_time_s < 0):
        raise ValueError("Invalid replay plan")
    rng = np.random.default_rng(seed)
    selected: list[str] = []
    observations: list[np.ndarray] = []
    covered: set[tuple[int, int, int]] = set()
    result = []
    distance_total = 0.0
    time_total = 0.0
    order = list(poses)
    uniform = [order[i] for i in np.linspace(0, len(order) - 1, budget, dtype=int)]
    for step in range(budget):
        distances = {name: (float(np.linalg.norm(pose.center_world -
                         poses[selected[-1]].center_world)) if selected else 0.0)
                     for name, pose in poses.items() if name not in selected}
        times = {name: distance / travel_speed_m_s + capture_time_s + decision_time_s
                 for name, distance in distances.items()}
        remaining = {name: poses[name] for name in distances
                     if (max_distance_m is None or distance_total + distances[name] <= max_distance_m)
                     and (max_time_s is None or time_total + times[name] <= max_time_s)}
        if not remaining or step < len(initial) and initial[step] not in remaining:
            break
        if step < len(initial):
            chosen, score = initial[step], None
        elif policy == "uniform":
            chosen = next((name for name in uniform if name in remaining), next(iter(remaining)))
            score = None
        elif policy == "random":
            chosen = rng.choice(list(remaining)).item()
            score = None
        elif policy == "poisson":
            choices = list(remaining)
            rng.shuffle(choices)
            distances = {name: min(np.linalg.norm(poses[name].center_world - poses[old].center_world)
                                   for old in selected) for name in choices}
            eligible = [name for name in choices if distances[name] >= poisson_radius_m]
            chosen = eligible[0] if eligible else max(choices, key=lambda name: distances[name])
            score = distances[chosen]
        else:
            known = np.concatenate(observations) if observations else np.empty((0, 3))
            scores = candidate_scores(known, remaining, K, width, height, policy)
            chosen = max(remaining, key=lambda name: (scores[name], -order.index(name)))
            score = scores[chosen]
        # До этой строки не вызывается reveal для оставшихся кандидатов.
        points = np.asarray(reveal(chosen), dtype=float)
        cells = surface_cells(points, voxel_m)
        new = len(cells - covered)
        distance = distances[chosen]
        distance_total += distance
        time_total += times[chosen]
        covered.update(cells)
        observations.append(points)
        selected.append(chosen)
        result.append({"step": step, "view_id": chosen, "predicted_score": score,
                       "new_surface_cells": new, "covered_surface_cells": len(covered),
                       "travel_distance_m": distance,
                       "cumulative_distance_m": distance_total,
                       "cumulative_time_s": time_total})
    return result
