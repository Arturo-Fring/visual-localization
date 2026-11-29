"""RGB score consumers. No poses or depth enter ranking or visual selection."""

from __future__ import annotations
import numpy as np
from uirs.research.keyviews import greedy_cover


def area_label(x: float, y: float, areas: list[dict]) -> str:
    """Half-open rectangles; ambiguous overlaps are invalid annotations."""
    labels = [
        a["id"]
        for a in areas
        if a["bounds_xy"][0] <= x < a["bounds_xy"][2]
        and a["bounds_xy"][1] <= y < a["bounds_xy"][3]
    ]
    if len(labels) > 1:
        raise ValueError("Overlapping place areas")
    return labels[0] if labels else "unknown"


def visual_graph(scores: np.ndarray, threshold: float) -> dict[str, set[str]]:
    scores = np.asarray(scores)
    if (
        scores.ndim != 2
        or scores.shape[0] != scores.shape[1]
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Require finite square reference scores")
    return {
        str(i): {
            str(j)
            for j in range(len(scores))
            if i != j and min(scores[i, j], scores[j, i]) >= threshold
        }
        for i in range(len(scores))
    }


def select_views(
    scores: np.ndarray, budget: int, method: str, threshold: float
) -> list[int]:
    """Equal cardinality: fill saturated greedy coverage in stable index order."""
    n = len(scores)
    if not 1 <= budget <= n:
        raise ValueError("Budget outside reference size")
    if method == "uniform":
        return np.linspace(0, n - 1, budget, dtype=int).tolist()
    if method != "greedy":
        raise ValueError("Unknown selection method")
    selected, _ = greedy_cover(visual_graph(scores, threshold), budget)
    indices = [int(i) for i in selected]
    indices.extend(i for i in range(n) if i not in indices)
    return indices[:budget]


def rank_places(scores: list[float], labels: list[str], minimum: float) -> dict:
    if len(scores) != len(labels) or not labels:
        raise ValueError("Scores and labels must be nonempty and aligned")
    values = {
        label: max(float(s) for s, l in zip(scores, labels) if l == label)
        for label in set(labels)
    }
    ranking = sorted(
        (label for label in values if values[label] > 0),
        key=lambda label: (-values[label], label),
    )
    if not ranking:
        return {"ranking": [], "score": 0.0, "prediction": "unknown", "tied": False}
    best = values[ranking[0]]
    tied = len(ranking) > 1 and values[ranking[1]] == best
    return {
        "ranking": ranking,
        "score": best,
        "prediction": ranking[0]
        if best >= minimum and best > 0 and not tied
        else "unknown",
        "tied": tied,
    }


def validate_physical_edges(nodes: list[str], edges: list[dict]) -> None:
    """Only explicit independent evidence may authorize routing constraints."""
    for edge in edges:
        if edge["source"] not in nodes or edge["target"] not in nodes:
            raise ValueError("Unknown physical endpoint")
        if edge.get("evidence_kind") not in {
            "robot_traversal",
            "collision_checked_path",
        } or not edge.get("evidence_path"):
            raise ValueError("Physical edge requires traversal/collision evidence")

        from pathlib import Path
        from uirs.research.lab import hash_file

        evidence = Path(edge["evidence_path"])
        if not evidence.is_file() or hash_file(evidence) != edge.get("evidence_sha256"):
            raise ValueError("Physical evidence is missing or has changed")
