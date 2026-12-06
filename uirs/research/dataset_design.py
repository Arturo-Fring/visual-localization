"""Проверки проектной конфигурации независимых симуляционных сессий."""

from __future__ import annotations

from collections import defaultdict, deque
from math import hypot


def inspect_dataset_design(config: dict) -> dict:
    """Проверить граф, маршруты, разделение сессий и бюджеты обследования.

    Цикломатическое число связного неориентированного графа равно E−V+1.
    Положительное число доказывает циклы в **заданном графе**, но не
    свободную проходимость в реальной collision-геометрии Gazebo.
    """
    nodes = config["nodes"]
    edges = config["undirected_physical_edges"]
    if len(nodes) < 4 or len(set(nodes)) != len(nodes):
        raise ValueError("Недостаточно уникальных узлов")
    adjacency: dict[str, set[str]] = defaultdict(set)
    edge_keys = set()
    for a, b in edges:
        if a not in nodes or b not in nodes or a == b:
            raise ValueError("Ребро с неизвестным или совпадающим концом")
        key = tuple(sorted((a, b)))
        if key in edge_keys:
            raise ValueError("Повтор физического ребра")
        edge_keys.add(key)
        adjacency[a].add(b)
        adjacency[b].add(a)
    reached = {next(iter(nodes))}
    queue = deque(reached)
    while queue:
        for neighbor in adjacency[queue.popleft()]:
            if neighbor not in reached:
                reached.add(neighbor)
                queue.append(neighbor)
    cycles = len(edges) - len(nodes) + 1
    if len(reached) != len(nodes) or cycles < 2:
        raise ValueError("Нужен связный граф минимум с двумя циклами")
    footprint = config["robot"]["footprint_radius_m"]
    corridor = config["geometry"]["corridor_width_m"]
    if corridor < 2 * (footprint + .1):
        raise ValueError("Коридор уже консервативного габарита робота")
    bounds = config["geometry"]["floor_bounds_xy"]
    for name, (x, y) in nodes.items():
        if not bounds[0] < x < bounds[2] or not bounds[1] < y < bounds[3]:
            raise ValueError(f"Узел вне пола: {name}")
    sessions = config["sessions"]
    roles = [row["role"] for row in sessions]
    if set(roles) != {"reference", "development", "calibration", "test"} or len(roles) != 4:
        raise ValueError("Требуются четыре независимые роли сессий")
    if len({row["seed"] for row in sessions}) != 4:
        raise ValueError("Сессии должны иметь разные seed")
    routes = {}
    for session in sessions:
        route = session["route"]
        if len(route) < 3 or any((a, b) not in edge_keys and (b, a) not in edge_keys
                                 for a, b in zip(route, route[1:])):
            raise ValueError(f"Разрыв маршрута {session['role']}")
        if not 0 < session["speed_mps"] <= config["robot"]["max_linear_speed_mps"]:
            raise ValueError("Скорость вне заданного лимита")
        routes[session["role"]] = {
            "waypoint_count": len(route),
            "length_m": sum(hypot(nodes[a][0] - nodes[b][0], nodes[a][1] - nodes[b][1])
                            for a, b in zip(route, route[1:])),
            "minimum_travel_seconds": 0.,
        }
        routes[session["role"]]["minimum_travel_seconds"] = (
            routes[session["role"]]["length_m"] / session["speed_mps"])
    named = {row["role"]: set(row["route"]) for row in sessions}
    known = set(config["known_places"])
    if not known <= named["reference"] or "Ucal" in named["reference"] | named["development"] | named["test"]:
        raise ValueError("Reference/unknown разделение нарушено")
    if "Utest" in named["reference"] | named["development"] | named["calibration"]:
        raise ValueError("Test-only unknown был раскрыт раньше времени")
    if "Ucal" not in named["calibration"] or "Utest" not in named["test"]:
        raise ValueError("Нет независимых unknown-ветвей")
    budget = config["sequential_survey"]
    if min(budget["max_frames"], budget["max_route_distance_m"],
           budget["max_elapsed_s"], budget["decision_interval_s"]) <= 0:
        raise ValueError("Бюджеты обследования должны быть положительными")
    return {"nodes": len(nodes), "edges": len(edges), "independent_cycles": cycles,
            "degree_one_branches": sorted(name for name in nodes if len(adjacency[name]) == 1),
            "routes": routes, "status": config["status"]}
