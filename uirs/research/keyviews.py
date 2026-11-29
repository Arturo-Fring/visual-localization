"""Selection on an explicit observation graph, independent of feature models."""

from __future__ import annotations


def greedy_cover(
    neighbors: dict[str, set[str]], budget: int
) -> tuple[list[str], set[str]]:
    """Greedy maximum closed-neighborhood coverage, with lexical tie breaking.

    For S selected views maximize f(S)=|union_{v in S} ({v} union N(v))|
    subject to |S|<=budget. Edges are supplied observations of covisibility,
    not navigable robot transitions. This optimizes a finite graph proxy;
    coverage is not a probability of successful localization on new images.
    """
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
