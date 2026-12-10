"""Планирование по текущему результату RGB-локализации."""

from uirs.topology import NoRouteError, TopologicalMap


def recognized_route(graph: TopologicalMap, start: str, goal: str) -> dict:
    """Вернуть маршрут текущего кадра либо причину отсутствия пути."""
    if goal not in graph.nodes:
        raise ValueError(f"Неизвестная цель: {goal}")
    result = {"start": start, "goal": goal, "route": [], "cost_m": None}
    if start == "unknown":
        return {**result, "status": "unknown"}
    try:
        path = graph.shortest_path(start, goal)
    except NoRouteError:
        return {**result, "status": "unreachable"}
    return {**result, "status": "at_goal" if start == goal else "planned",
            "route": list(path.node_ids), "cost_m": path.total_cost}
