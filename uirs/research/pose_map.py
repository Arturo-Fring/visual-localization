"""Minimal pose-map baseline from metric relative poses; no global optimization."""

from __future__ import annotations


def integrate_pose_forest(view_ids: list[str], edges: list[dict]) -> dict:
    """Choose a deterministic spanning forest; each component starts at identity.

    An edge stores T_j_i mapping camera i to camera j. Thus a known T_c_i
    gives T_c_j = T_c_i @ inverse(T_j_i). Loop constraints are retained as
    inputs but not optimized. Components have independent coordinate gauges.
    This is a pose graph/map, never evidence of a traversable robot graph.
    """
    import numpy as np
    from collections import deque

    adjacency = {i: [] for i in view_ids}
    for edge in edges:
        a, b = edge["first"], edge["second"]
        if a not in adjacency or b not in adjacency:
            raise ValueError("Unknown pose-map endpoint")
        transform = np.asarray(edge["T_second_first"], dtype=float)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError("Invalid relative transform")
        adjacency[a].append((b, transform))
        adjacency[b].append((a, np.linalg.inv(transform)))
    nodes = {}
    for root in sorted(view_ids):
        if root in nodes:
            continue
        nodes[root] = {"component": root, "T_component_camera": np.eye(4).tolist()}
        queue = deque([root])
        while queue:
            first = queue.popleft()
            for second, transform in sorted(adjacency[first], key=lambda pair: pair[0]):
                if second in nodes:
                    continue
                pose = np.asarray(nodes[first]["T_component_camera"]) @ np.linalg.inv(
                    transform
                )
                nodes[second] = {"component": root, "T_component_camera": pose.tolist()}
                queue.append(second)
    return {
        "representation": "metric_pose_forest",
        "nodes": nodes,
        "components": len({r["component"] for r in nodes.values()}),
        "edges": edges,
        "optimization": "none; deterministic spanning tree per component",
        "GT_used": False,
    }
