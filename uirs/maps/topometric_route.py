"""Минимальная память наблюдений вдоль направленного топометрического маршрута."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RouteMatch:
    """Оценка положения на ребре и визуальное свидетельство одного кадра."""

    reference_id: str
    similarity: float
    arc_length_m: float
    from_node: str
    to_node: str
    edge_fraction: float


@dataclass(frozen=True)
class TopometricRoute:
    """Упорядоченная память маршрута с метрической длиной и дескрипторами.

    `node_s_m` — строго возрастающие расстояния узлов от начала маршрута,
    `observation_s_m` — N координат снятых кадров в тех же метрах,
    `descriptors` — N×D L2-нормированных глобальных RGB-признаков.
    Метрическая шкала может быть получена из одометрии или привилегированной
    reference-позы; источник обязан указываться в метаданных эксперимента.
    Само визуальное сопоставление query координат не получает.
    """

    node_ids: tuple[str, ...]
    node_s_m: np.ndarray
    observation_ids: tuple[str, ...]
    observation_s_m: np.ndarray
    descriptors: np.ndarray

    def __post_init__(self) -> None:
        """Проверить размерности, конечность и монотонность маршрута."""
        n = len(self.observation_ids)
        if (len(self.node_ids) < 2 or self.node_s_m.shape != (len(self.node_ids),)
                or self.observation_s_m.shape != (n,)
                or self.descriptors.ndim != 2 or self.descriptors.shape[0] != n
                or n == 0 or not np.isfinite(self.node_s_m).all()
                or not np.isfinite(self.observation_s_m).all()
                or not np.isfinite(self.descriptors).all()
                or not np.all(np.diff(self.node_s_m) > 0)
                or not np.all(np.diff(self.observation_s_m) >= 0)
                or self.observation_s_m[0] < self.node_s_m[0]
                or self.observation_s_m[-1] > self.node_s_m[-1]
                or not np.allclose(np.linalg.norm(self.descriptors, axis=1), 1, atol=1e-3)):
            raise ValueError("Некорректная топометрическая память маршрута")

    def match(self, descriptor: np.ndarray) -> RouteMatch:
        """Найти ближайший RGB-дескриптор и координату внутри ребра.

        Косинусное сходство q·d_i ищется по всему маршруту без временного
        фильтра и без ограничений физического графа. Победитель задаёт
        s_i; для соседних узлов a,b доля ребра равна (s_i-s_a)/(s_b-s_a).
        Это дискретная оценка по эталонному кадру, не интерполяция позы
        query и не калиброванная вероятность.
        """
        query = np.asarray(descriptor, dtype=float)
        if query.shape != (self.descriptors.shape[1],) or not np.isfinite(query).all():
            raise ValueError("Размерность query-дескриптора не совпадает с картой")
        norm = np.linalg.norm(query)
        if norm <= 0:
            raise ValueError("Нулевой query-дескриптор")
        scores = self.descriptors @ (query / norm)
        index = int(np.argmax(scores))
        arc = float(self.observation_s_m[index])
        edge = min(int(np.searchsorted(self.node_s_m, arc, side="right")) - 1,
                   len(self.node_ids) - 2)
        edge = max(edge, 0)
        start, end = self.node_s_m[edge:edge + 2]
        return RouteMatch(self.observation_ids[index], float(scores[index]), arc,
                          self.node_ids[edge], self.node_ids[edge + 1],
                          float((arc - start) / (end - start)))

    def nearest_node_s(self, arc_length_m: float) -> float:
        """Квантизовать координату маршрута к ближайшему узлу для контроля."""
        return float(self.node_s_m[np.argmin(abs(self.node_s_m - arc_length_m))])
