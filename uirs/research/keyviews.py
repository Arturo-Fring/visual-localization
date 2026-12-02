"""Отбор на явном графе наблюдений независимо от моделей признаков."""

from __future__ import annotations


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
