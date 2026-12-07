"""Построение коридорной геометрии Loop House из исследовательской конфигурации."""

from __future__ import annotations

from collections.abc import Mapping
from math import atan2, hypot
from xml.etree import ElementTree as ET

from shapely.geometry import LineString
from shapely.ops import unary_union


def corridor_polygon(config: Mapping):
    """Объединить прямые проходы шириной `corridor_width_m` в плоскости XY, м.

    Граф задаёт осевые линии. Буфер половины ширины образует свободную
    область; он ещё не доказывает динамическую проходимость модели youBot.
    """
    nodes = config["nodes"]
    half_width = float(config["geometry"]["corridor_width_m"]) / 2
    if half_width <= 0:
        raise ValueError("Ширина коридора должна быть положительной")
    segments = [LineString([nodes[a], nodes[b]]).buffer(
        half_width, cap_style="square", join_style="mitre")
        for a, b in config["undirected_physical_edges"]]
    polygon = unary_union(segments)
    if polygon.is_empty or not polygon.is_valid:
        raise ValueError("Коридоры образовали некорректную область")
    return polygon


def certify_centerlines(config: Mapping, *, tracking_margin_m: float = .1) -> dict:
    """Проверить swept disk робота вдоль каждого заданного ребра.

    Радиус диска равен радиусу footprint + tracking margin + половине
    толщины стены. Последний член консервативно учитывает, что стеновая
    collision-box центрирована на границе коридора. Проверка не моделирует
    arm, динамику mecanum, контакты и ошибки контроллера.
    """
    if tracking_margin_m < 0:
        raise ValueError("Отрицательный запас недопустим")
    shape = corridor_polygon(config)
    radius = (float(config["robot"]["footprint_radius_m"]) + tracking_margin_m
              + float(config["geometry"]["wall_thickness_m"]) / 2)
    edges = []
    for a, b in config["undirected_physical_edges"]:
        line = LineString([config["nodes"][a], config["nodes"][b]])
        if not shape.covers(line.buffer(radius, cap_style="round")):
            raise ValueError(f"Нет геометрического зазора для ребра {a}–{b}")
        edges.append({"source": a, "target": b,
                      "length_m": float(line.length),
                      "minimum_boundary_clearance_m": float(line.distance(shape.boundary)),
                      "status": "static_swept_disk_only"})
    return {"footprint_radius_m": config["robot"]["footprint_radius_m"],
            "tracking_margin_m": tracking_margin_m,
            "wall_half_thickness_m": config["geometry"]["wall_thickness_m"] / 2,
            "swept_radius_m": radius, "corridor_area_m2": float(shape.area),
            "edges": edges, "dynamic_traversal": "pending"}


def _box_model(world: ET.Element, name: str, center: tuple[float, float, float],
               size: tuple[float, float, float], color: str,
               *, collision: bool = True, yaw: float = 0.) -> None:
    """Добавить статический SDF-box, сохранив collision и visual отдельно."""
    model = ET.SubElement(world, "model", name=name)
    ET.SubElement(model, "static").text = "true"
    ET.SubElement(model, "pose").text = (
        f"{center[0]:.6f} {center[1]:.6f} {center[2]:.6f} 0 0 {yaw:.8f}")
    link = ET.SubElement(model, "link", name="body")
    if collision:
        body = ET.SubElement(link, "collision", name="solid")
        geometry = ET.SubElement(body, "geometry")
        ET.SubElement(ET.SubElement(geometry, "box"), "size").text = " ".join(map(str, size))
    visual = ET.SubElement(link, "visual", name="appearance")
    geometry = ET.SubElement(visual, "geometry")
    ET.SubElement(ET.SubElement(geometry, "box"), "size").text = " ".join(map(str, size))
    material = ET.SubElement(visual, "material")
    ET.SubElement(material, "ambient").text = color
    ET.SubElement(material, "diffuse").text = color


def build_world(config: Mapping, lighting: str) -> str:
    """Вернуть автономный Gazebo Classic SDF 1.6 для одной lighting-сессии.

    Стены следуют границе объединённых коридоров. Материалы панелей
    делают две пары мест похожими; панели visual-only, чтобы они не
    противоречили сертификату проходов. Освещение различается по сессиям.
    """
    palette = {"day_uniform": ("0.80 0.80 0.80 1", None),
               "day_side": ("0.45 0.45 0.48 1", (5., -4., 3.)),
               "evening_mixed": ("0.25 0.23 0.20 1", (-5., 2., 2.4)),
               "night_spot": ("0.10 0.10 0.14 1", (3., 1., 2.4))}
    if lighting not in palette:
        raise ValueError(f"Неизвестный режим освещения: {lighting}")
    root = ET.Element("sdf", version="1.6")
    world = ET.SubElement(root, "world", name="loop_house")
    ET.SubElement(world, "gravity").text = "0 0 -9.81"
    ambient, light_position = palette[lighting]
    scene = ET.SubElement(world, "scene")
    ET.SubElement(scene, "ambient").text = ambient
    ET.SubElement(scene, "background").text = "0.10 0.12 0.16 1"
    if light_position is not None:
        light = ET.SubElement(world, "light", name="side_lamp", type="point")
        ET.SubElement(light, "pose").text = " ".join(map(str, (*light_position, 0, 0, 0)))
        ET.SubElement(light, "diffuse").text = "0.85 0.80 0.72 1"
        attenuation = ET.SubElement(light, "attenuation")
        ET.SubElement(attenuation, "range").text = "25"
        ET.SubElement(attenuation, "constant").text = "0.2"
        ET.SubElement(attenuation, "linear").text = "0.02"
        ET.SubElement(attenuation, "quadratic").text = "0.01"
    else:
        light = ET.SubElement(world, "light", name="ceiling_light", type="directional")
        ET.SubElement(light, "direction").text = "-0.2 0.1 -1"
        ET.SubElement(light, "diffuse").text = "0.8 0.8 0.8 1"
    xmin, ymin, xmax, ymax = config["geometry"]["floor_bounds_xy"]
    _box_model(world, "floor", ((xmin+xmax)/2, (ymin+ymax)/2, -.10),
               (xmax-xmin, ymax-ymin, .20), "0.55 0.55 0.53 1")
    boundary = corridor_polygon(config).boundary
    rings = list(boundary.geoms) if hasattr(boundary, "geoms") else [boundary]
    wall_height = float(config["geometry"]["wall_height_m"])
    wall_thickness = float(config["geometry"]["wall_thickness_m"])
    wall_count = 0
    for ring in rings:
        for (x0, y0), (x1, y1) in zip(ring.coords, list(ring.coords)[1:]):
            length = hypot(x1-x0, y1-y0)
            if length < 1e-7:
                continue
            _box_model(world, f"wall_{wall_count:03d}",
                       ((x0+x1)/2, (y0+y1)/2, wall_height/2),
                       (length + wall_thickness, wall_thickness, wall_height),
                       "0.70 0.69 0.64 1", yaw=atan2(y1-y0, x1-x0))
            wall_count += 1
    nodes = config["nodes"]
    for index, pair in enumerate(config["geometry"]["repeated_visual_pairs"]):
        for name in pair:
            x, y = nodes[name]
            _box_model(world, f"repeated_panel_{index}_{name}",
                       (x, y+.55, 1.2), (.4, .04, .7),
                       "0.18 0.29 0.48 1" if index == 0 else "0.48 0.29 0.18 1",
                       collision=False)
    for name in ("Ucal", "Utest"):
        x, y = nodes[name]
        _box_model(world, f"unknown_marker_{name}", (x, y+.5, 1.2),
                   (.45, .05, .5), "0.65 0.20 0.18 1" if name == "Ucal"
                   else "0.16 0.65 0.32 1", collision=False)
    # Повторные пары получают один и тот же двухцветный рисунок; остальные
    # места имеют собственные комбинации. Все панели визуальные: сертификат
    # проходимости основан только на реальных collision-стенах.
    patterns = {"W0": ("0.15 0.46 0.30 1", "0.72 0.72 0.22 1"),
                "C0": ("0.30 0.19 0.58 1", "0.65 0.40 0.19 1"),
                "E0": ("0.64 0.21 0.22 1", "0.25 0.56 0.58 1"),
                "W1": ("0.20 0.35 0.70 1", "0.78 0.63 0.22 1"),
                "E1": ("0.20 0.35 0.70 1", "0.78 0.63 0.22 1"),
                "C1": ("0.51 0.32 0.56 1", "0.24 0.56 0.34 1"),
                "W2": ("0.65 0.30 0.23 1", "0.18 0.48 0.59 1"),
                "E2": ("0.65 0.30 0.23 1", "0.18 0.48 0.59 1"),
                "C2": ("0.24 0.60 0.57 1", "0.59 0.36 0.20 1"),
                "S": ("0.59 0.48 0.18 1", "0.31 0.35 0.64 1")}
    for name, colors in patterns.items():
        x, y = nodes[name]
        for index, color in enumerate(colors):
            _box_model(world, f"place_pattern_{name}_{index}",
                       (x-.18+index*.36, y-.55, 1.05), (.20, .04, .45),
                       color, collision=False)
    edge_colors = ("0.61 0.26 0.25 1", "0.19 0.48 0.58 1",
                   "0.65 0.57 0.17 1", "0.29 0.55 0.31 1",
                   "0.51 0.30 0.59 1")
    smooth = set(config["geometry"]["smooth_wall_edge"])
    for edge_index, (a, b) in enumerate(config["undirected_physical_edges"]):
        if {a, b} == smooth:
            continue
        x0, y0 = nodes[a]
        x1, y1 = nodes[b]
        length = hypot(x1-x0, y1-y0)
        nx, ny = -(y1-y0)/length, (x1-x0)/length
        yaw = atan2(y1-y0, x1-x0)
        for side in (-1, 1):
            _box_model(world, f"edge_poster_{edge_index:02d}_{side:+d}",
                       ((x0+x1)/2 + side*.76*nx,
                        (y0+y1)/2 + side*.76*ny, 1.15),
                       (.62, .025, .48), edge_colors[edge_index % len(edge_colors)],
                       collision=False, yaw=yaw)
    return ET.tostring(root, encoding="unicode") + "\n"
