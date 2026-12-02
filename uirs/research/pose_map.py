"""Базовая карта метрических поз без глобальной оптимизации."""

from __future__ import annotations

from uirs.geometry.pose_edges import RelativePoseEdge


def integrate_pose_forest(view_ids: list[str], edges: list[dict]) -> dict:
    """Построить детерминированный остов; корень каждой компоненты равен I.

    Ребро хранит T_j_i: координаты камеры i → камеры j. Из известной
    T_c_i получаем T_c_j = T_c_i @ inverse(T_j_i). Петли сохраняются во
    входных данных, но не оптимизируются. Каждая компонента имеет собственную
    систему координат. Граф поз не доказывает проходимость для робота.
    """
    import numpy as np
    from collections import deque

    adjacency = {i: [] for i in view_ids}
    for row in edges:
        edge = RelativePoseEdge.from_mapping(row)
        edge.require_metric()
        a, b = edge.first, edge.second
        if a not in adjacency or b not in adjacency:
            raise ValueError("Unknown pose-map endpoint")
        transform = edge.T_second_first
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
