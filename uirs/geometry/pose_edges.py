"""Структура относительной позы и явный признак масштаба переноса.

T_second_first ∈ SE(3) переводит координаты первой камеры во вторую.
Её перенос измеряется в метрах только при translation_scale='metric'.
Для RGB essential pose направление переноса известно, а длина произвольна.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping, Any

import numpy as np


TranslationScale = Literal["metric", "unknown"]


@dataclass(frozen=True)
class RelativePoseEdge:
    """Ориентированное измерение между двумя различными наблюдениями.

    Матрица 4×4 описывает переход из первой камеры во вторую. Единица
    переноса определяется полем translation_scale; вращение всегда SO(3).
    """

    first: str
    second: str
    T_second_first: np.ndarray
    translation_scale: TranslationScale

    @classmethod
    def from_mapping(
        cls, row: Mapping[str, Any], *, legacy_metric: bool = False,
    ) -> "RelativePoseEdge":
        """Прочитать ребро; старый формат без масштаба разрешить лишь явно.

        В исторических метрических файлах поля translation_scale не было.
        legacy_metric=True предназначен только для заведомо таких файлов.
        """
        first = row.get("first", row.get("source"))
        second = row.get("second", row.get("target"))
        if (not isinstance(first, str) or not first or not isinstance(second, str)
                or not second or first == second):
            raise ValueError("Relative edge needs distinct nonempty endpoints")
        scale = row.get("translation_scale")
        if scale is None and legacy_metric:
            scale = "metric"
        if scale not in ("metric", "unknown"):
            raise ValueError("translation_scale must be metric or unknown")
        matrix = np.asarray(row.get("T_second_first"), dtype=float)
        if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
                or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8)
                or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=1e-5)):
            raise ValueError("Relative edge requires a rigid SE(3) matrix")
        return cls(first, second, matrix, scale)

    def require_metric(self) -> None:
        """Запретить использование безмасштабного переноса в метрическом PGO."""
        if self.translation_scale != "metric":
            raise ValueError("Metric pose graph requires metric translations")


def rotation_edges_from_graph(
    node_ids: list[str], rows: list[dict[str, Any]],
) -> list[tuple[int, int, np.ndarray]]:
    """Взять SO(3)-часть оценённых рёбер для усреднения вращений.

    Возвращаются индексы узлов и матрицы R_second_first формы 3×3.
    Масштаб переноса не нужен и потому не проверяется на метричность.
    """
    if len(set(node_ids)) != len(node_ids):
        raise ValueError("Observation IDs must be unique")
    indices = {name: index for index, name in enumerate(node_ids)}
    output = []
    for row in rows:
        if row.get("status", "estimated") != "estimated":
            continue
        edge = RelativePoseEdge.from_mapping(row)
        if edge.first not in indices or edge.second not in indices:
            raise ValueError("Relative edge references unknown observation")
        output.append((indices[edge.first], indices[edge.second],
                       edge.T_second_first[:3, :3]))
    return output
