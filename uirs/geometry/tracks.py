"""Формирование треков 3D-ориентиров из попарных соответствий ключевых точек."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class FeatureId:
    """Идентификатор ключевой точки внутри одного изображения."""

    view_id: str
    index: int


def build_tracks(matches: list[tuple[FeatureId, FeatureId]]) -> list[list[FeatureId]]:
    """Объединить транзитивные пары в треки без двух точек одного вида.

    Рёбра должны быть предварительно геометрически проверены. Конфликт
    (разные признаки одного кадра в одном треке) выявляется явно: обычное
    union-find без этой проверки создало бы невозможный 3D-ориентир.
    """
    parent: dict[FeatureId, FeatureId] = {}
    members: dict[FeatureId, set[FeatureId]] = {}

    def root(feature: FeatureId) -> FeatureId:
        """Найти представитель множества со сжатием пути."""
        if feature not in parent:
            parent[feature] = feature
            members[feature] = {feature}
        if parent[feature] != feature:
            parent[feature] = root(parent[feature])
        return parent[feature]

    for first, second in matches:
        if not first.view_id or not second.view_id or first.index < 0 or second.index < 0:
            raise ValueError("Invalid feature ID")
        if first.view_id == second.view_id:
            raise ValueError("A match requires different views")
        a, b = root(first), root(second)
        if a == b:
            continue
        if {item.view_id for item in members[a]} & {item.view_id for item in members[b]}:
            raise ValueError("Track contains conflicting features from one view")
        parent[b] = a
        members[a].update(members.pop(b))
    return sorted((sorted(items) for items in members.values() if len(items) >= 2),
                  key=lambda track: track[0])
