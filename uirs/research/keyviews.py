"""Отбор на явном графе наблюдений независимо от моделей признаков."""

from __future__ import annotations

from collections.abc import Mapping, Iterable


def greedy_cover(
    neighbors: dict[str, set[str]], budget: int
) -> tuple[list[str], set[str]]:
    """Жадно увеличить покрытие замкнутых окрестностей при бюджете |S|≤B.

    Целевая функция f(S)=|∪_{v∈S} ({v}∪N(v))|. Равные выигрыши
    разрешаются лексически. Рёбра описывают наблюдения совместной видимости,
    не проходимость; покрытие не равно вероятности успешной локализации."""
    if budget < 0 or any(
        not adjacent.issubset(neighbors) for adjacent in neighbors.values()
    ):
        raise ValueError("Invalid budget or graph endpoint")
    selected = []
    covered: set[str] = set()
    remaining = set(neighbors)
    while remaining and len(selected) < budget:
        best = min(remaining, key=lambda v: (-len(({v} | neighbors[v]) - covered), v))
        gain = ({best} | neighbors[best]) - covered
        if not gain:
            break
        selected.append(best)
        covered.update(gain)
        remaining.remove(best)
    return selected, covered


def landmark_coverage(
    tracks_by_view: Mapping[str, Iterable[int]], selected: Iterable[str],
    *, required_views: int = 1,
) -> float:
    """Долю уникальных 3D-ориентиров, видимых хотя бы в `required_views` кадрах.

    P_v — множество ID 3D-точек в кадре v. Для выбранного S число
    наблюдений точки p равно c_p(S)=∑[p∈P_v]. Возвращается доля точек
    с c_p(S)≥required_views среди объединения всех P_v. При пустом
    объединении возвращается 0. ID должны относиться к одной SfM-модели.
    """
    if required_views <= 0:
        raise ValueError("required_views must be positive")
    tracks = {name: set(points) for name, points in tracks_by_view.items()}
    chosen = list(selected)
    if set(chosen) - tracks.keys() or len(chosen) != len(set(chosen)):
        raise ValueError("Unknown or repeated view")
    universe = set().union(*tracks.values()) if tracks else set()
    if not universe:
        return 0.0
    counts = {point: 0 for point in universe}
    for name in chosen:
        for point in tracks[name]:
            counts[point] += 1
    return sum(count >= required_views for count in counts.values()) / len(universe)


def greedy_landmark_cover(
    tracks_by_view: Mapping[str, Iterable[int]], budget: int,
    *, saturation: int = 1,
) -> list[str]:
    """Выбрать кадры по убывающему приросту ∑ₚ min(cₚ(S), saturation).

    При saturation=1 это Maximum Coverage реальных 3D-точек.
    При saturation=2 отбор поощряет повторное наблюдение ориентира,
    полезное для триангуляции. Равные приросты разрешаются по ID кадра.
    """
    if budget < 0 or saturation <= 0:
        raise ValueError("Invalid selection budget or saturation")
    tracks = {name: set(points) for name, points in tracks_by_view.items()}
    selected: list[str] = []
    counts: dict[int, int] = {}
    remaining = set(tracks)
    while remaining and len(selected) < budget:
        best = min(remaining, key=lambda name: (
            -sum(counts.get(point, 0) < saturation for point in tracks[name]), name))
        selected.append(best)
        remaining.remove(best)
        for point in tracks[best]:
            counts[point] = counts.get(point, 0) + 1
    return selected
