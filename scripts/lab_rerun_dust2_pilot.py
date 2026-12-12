#!/usr/bin/env python3
"""Интерактивная запись Rerun для двух пилотных проездов оригинальной Dust II."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import rerun as rr
import rerun.blueprint as bp

from lab_rerun import ROOT, BLUE, ORANGE, WHITE, log_camera
from uirs.research.lab import verify_file

ROLES = ("reference", "query")
COLORS = dict(zip(ROLES, (BLUE, ORANGE)))


def read_json(path):
    """Прочитать файл метаданных записи."""
    return json.loads(path.read_text())


def layout(center, depth, textured, map_first):
    """Расположить пространственные слои, синхронные изображения и диагностику."""
    common = ["+ /world/routes/**", "+ /world/cameras/**", "- /world/cameras/reference/camera/depth", "- /world/cameras/query/camera/depth"]
    controls = bp.EyeControls3D(position=center + [2., -4., 8.], look_target=center, eye_up=[0, 0, 1])
    layers = [("Сцена", "visual"), ("Коллизии", "physical"), ("NavMesh", "navigation")]
    world_views = [bp.Spatial3DView(name=name, origin="/world",
                   contents=[*common, f"+ /world/geometry/{layer}"],
                   eye_controls=controls, background=WHITE, line_grid=False)
                   for name, layer in layers]
    if textured:
        world_views.append(bp.Spatial3DView(name="Текстурированная карта", origin="/world",
                           contents=[*common, "+ /world/geometry/textured"],
                           eye_controls=bp.EyeControls3D(position=[28, -50, 180], look_target=[24, 16, 0], eye_up=[0, 0, 1]),
                           background=WHITE, line_grid=False))
    if textured:
        world_views.insert(0 if map_first else 1, world_views.pop())
    rgb = bp.Vertical(*(bp.Spatial2DView(name=f"{role} · RGB", origin=f"/sensor/{role}/rgb")
                        for role in ROLES), name="RGB")
    images = [rgb]
    if depth:
        images.append(bp.Vertical(*(bp.Spatial2DView(name=f"{role} · Depth, м",
                                  origin=f"/sensor/{role}/depth") for role in ROLES), name="Depth"))
        world_views.append(bp.Spatial3DView(name="Облака точек с камер", origin="/world",
                           contents=["+ /world/routes/**", "+ /world/cameras/**"],
                           eye_controls=controls, background=WHITE, line_grid=False))
    notes = bp.TextDocumentView(name="Кадры и проверка сцены", origin="/inspection")
    return bp.Blueprint(
        bp.Tabs(bp.Horizontal(bp.Tabs(*world_views, name="Слои среды"),
                              bp.Tabs(*images), column_shares=[1.55, 1], name="Стенд"),
                bp.Vertical(*[bp.Horizontal(
                    bp.Spatial2DView(name=f"{role} · RGB", origin=f"/sensor/{role}/rgb"),
                    *([bp.Spatial2DView(name=f"{role} · Depth, м", origin=f"/sensor/{role}/depth")]
                      if depth else []),
                ) for role in ROLES], name="Исходные кадры"),
                bp.Horizontal(bp.Vertical(
                    bp.Spatial3DView(name="Ближайшая поза reference", origin="/world",
                                     contents=["+ /world/routes/**", "+ /world/geometry/visual", "+ /world/revisit/**"],
                                     eye_controls=controls, background=WHITE, line_grid=False),
                    bp.TextDocumentView(name="Разность поз", origin="/revisit/diagnostic")),
                    bp.Vertical(
                        bp.Spatial2DView(name="query · RGB", origin="/sensor/query/rgb"),
                        bp.Spatial2DView(name="Ближайший по XY reference · RGB", origin="/revisit/reference_rgb")),
                    column_shares=[1.55, 1], name="Повторные визиты"),
                bp.Horizontal(notes, bp.Tabs(
                    bp.TimeSeriesView(name="Уклон опоры, °", origin="/metrics/slope"),
                    bp.TimeSeriesView(name="Доля валидной глубины", origin="/metrics/depth"),
                    name="По времени"), name="Диагностика")),
        bp.TimePanel(timeline="elapsed", state="expanded", play_state="paused"),
        bp.BlueprintPanel(state="collapsed"), bp.SelectionPanel(expanded=False),
        auto_layout=False, auto_views=False,
    )


def mesh_colors(vertices, triangles, color):
    """Добавить оттенки по ориентации граней для читаемости нетекстурного слоя."""
    points = vertices[triangles]
    normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    shade = .58 + .42 * abs(normals @ np.array([-.36, .44, .82]))
    totals = np.zeros(len(vertices))
    counts = np.zeros(len(vertices))
    for corner in triangles.T:
        np.add.at(totals, corner, shade)
        np.add.at(counts, corner, 1)
    return ((totals / np.maximum(counts, 1))[:, None] * np.asarray(color)).astype(np.uint8)


def log_static(simulation, routes, data):
    """Записать геометрию аудитора и плотные траектории отдельно от наблюдений."""
    rr.log("world", rr.ViewCoordinates.RFU, static=True)
    colors = {"visual": (191, 184, 169), "physical": (137, 163, 182), "navigation": (144, 178, 164)}
    with np.load(simulation / "viewer_meshes.npz", allow_pickle=False) as mesh:
        for layer, color in colors.items():
            vertices, triangles = (mesh[f"{layer}_{key}"] for key in ("vertices", "triangles"))
            rr.log(f"world/geometry/{layer}", rr.Mesh3D(
                vertex_positions=vertices, triangle_indices=triangles,
                vertex_colors=mesh_colors(vertices, triangles, color)), static=True)
    for role, route in routes.items():
        floor = np.array(route["floor_xyz_m"]) + [0, 0, .09]
        color = COLORS[role]
        rr.log(f"world/routes/{role}/path", rr.LineStrips3D([floor], colors=color, radii=.027), static=True)
        rr.log(f"world/routes/{role}/start", rr.Arrows3D(
            origins=floor[[0]], vectors=(floor[4] - floor[0])[None], colors=color, radii=.05), static=True)
        rr.log(f"world/routes/{role}/end", rr.Points3D(
            floor[[-1]], colors=color, radii=.075), static=True)
    comparison = data["downward_ray_comparison"]
    lines = [f"- {label} · {comparison[key]['within_0_10_m']}/{data['area_weighted_samples']} проб в пределах 10 см"
             for key, label in (("nav_physical", "NavMesh / физика"),
                                ("nav_visual", "NavMesh / визуальный слой"),
                                ("physical_visual", "Физика / визуальный слой"))]
    rr.log("/inspection/geometry", rr.TextDocument(
        "### Оригинальная Dust II · Blender\n\n"
        "Синий — reference, оранжевый — query. Общая шкала времени отсчитывается от старта каждого проезда.\n\n"
        + "\n".join(lines), media_type=rr.MediaType.MARKDOWN), static=True)


def log_capture(sensor, simulation, calibration, rows, routes):
    """Проверить и записать каждый кадр с калиброванным фрустумом."""
    shape = (calibration["height"], calibration["width"])
    for role in ROLES:
        previous_stamp = -1
        for row, frame in zip(rows[role], routes[role]["frames"]):
            ident, stamp = row["id"], row["stamp_ns"]
            truth = read_json(simulation / "evaluation" / f"{ident}.json")
            if truth["id"] != ident or truth["stamp_ns"] != stamp or stamp <= previous_stamp:
                raise ValueError(f"Манифесты времени и позы расходятся: {ident}")
            previous_stamp = stamp
            rgb = sensor / row["rgb"]
            if not verify_file(rgb, row["sha256"]["rgb.png"]) :
                raise ValueError(f"Повреждённый RGB: {ident}")
            with Image.open(rgb) as decoded:
                if decoded.size != shape[::-1] or decoded.mode != "RGB":
                    raise ValueError(f"Некорректный RGB: {ident}")
                decoded.load()
            transform = np.asarray(truth["T_world_optical"])
            rr.set_time("elapsed", duration=stamp / 1e9)
            camera = f"world/cameras/{role}"
            log_camera(camera, calibration, transform, scale=.48)
            rr.log(camera + "/direction",
                   rr.Arrows3D(origins=[[0, 0, 0]], vectors=[[0, 0, .75]], colors=COLORS[role], radii=.025))
            rr.log(camera + "/position", rr.Points3D([[0, 0, 0]], colors=COLORS[role], radii=.065))
            rr.log(f"sensor/{role}/rgb", rr.EncodedImage(path=rgb))
            rr.log(f"metrics/slope/{role}", rr.Scalars(frame["slope_deg"]))
            details = [f"### {ident} · {stamp / 1e9:.2f} с",
                       f"Уклон опоры {frame['slope_deg']:.2f}° · Δz NavMesh {frame['nav_delta_m']:.3f} м"]
            if "depth" in row:
                depth = sensor / row["depth"]
                if not verify_file(depth, row["sha256"]["depth_m.npy"]):
                    raise ValueError(f"Повреждён Depth: {ident}")
                z = np.load(depth, allow_pickle=False)
                if z.shape != shape or z.dtype != np.float32:
                    raise ValueError(f"Некорректный Depth: {ident}")
                fraction = np.isfinite(z).mean()
                if not np.isclose(fraction, row["valid_depth_fraction"]):
                    raise ValueError(f"Неверная доля валидного Depth: {ident}")
                render = rr.DepthImage(z, meter=1.0, colormap="Viridis",
                                       depth_range=[calibration["near_m"], calibration["far_m"]])
                rr.log(f"sensor/{role}/depth", render)
                rr.log(camera + "/camera/depth", render)
                rr.log(f"metrics/depth/{role}", rr.Scalars(fraction))
                details.append(f"Валидные пиксели optical Z · {fraction:.1%}")
            rr.log(f"inspection/{role}", rr.TextDocument("\n\n".join(details), media_type=rr.MediaType.MARKDOWN))
    rr.reset_time()


def log_revisits(sensor, rows, routes):
    """По GT сопоставить ближайшие по XY позиции исключительно для инспекции."""
    reference, query = (np.array([frame["xyz_rpy"] for frame in routes[role]["frames"][:len(rows[role])]])
                        for role in ROLES)
    distance = np.linalg.norm(query[:, None, :2] - reference[None, :, :2], axis=2)
    for i, index in enumerate(distance.argmin(axis=1)):
        a, b = rows["reference"][index], rows["query"][i]
        rr.set_time("elapsed", duration=b["stamp_ns"] / 1e9)
        rr.log("/world/revisit/pair", rr.LineStrips3D([[reference[index, :3], query[i, :3]]],
               colors=(96, 123, 108), radii=.024))
        rr.log("/world/revisit/reference", rr.Points3D(reference[[index], :3], colors=BLUE, radii=.086))
        rr.log("/world/revisit/query", rr.Points3D(query[[i], :3], colors=ORANGE, radii=.086))
        rr.log("/revisit/reference_rgb", rr.EncodedImage(path=sensor / a["rgb"]))
        delta = query[i, 5] - reference[index, 5]
        yaw = abs(np.degrees(np.arctan2(np.sin(delta), np.cos(delta))))
        rr.log("/revisit/diagnostic", rr.TextDocument(
               f"**{b['id']} ↔ {a['id']}** · {distance[i, index]:.2f} м по XY · {yaw:.1f}° по yaw\n\n"
               "Сопоставление по истинным позам для аудита покрытия.", media_type=rr.MediaType.MARKDOWN))
    rr.reset_time()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, nargs="?", default=ROOT / ".lab/dust2/original-pilot")
    parser.add_argument("--output", type=Path, default=ROOT / ".lab/rerun/dust2-original-pilot.rrd")
    parser.add_argument("--textured", type=Path)
    parser.add_argument("--map-first", action="store_true")
    args = parser.parse_args()
    sensor, simulation = args.dataset / "sensor", args.dataset / "simulation"
    status = read_json(args.dataset / "status.json")["status"]
    if status not in {"passed", "smoke"}:
        raise ValueError("Для Rerun требуется законченная запись")
    routes, geometry = (read_json(simulation / file) for file in ("routes.json", "geometry.json"))
    calibration = read_json(sensor / "camera.json")
    rows = {role: read_json(sensor / role / "observations.json") for role in ROLES}
    if any(len(rows[role]) != (1 if status == "smoke" else len(routes[role]["frames"])) for role in ROLES):
        raise ValueError("Неполная последовательность")
    depth_flags = {"depth" in row for frames in rows.values() for row in frames}
    if len(depth_flags) != 1:
        raise ValueError("Неполный Depth в записи")
    center = np.concatenate([routes[role]["floor_xyz_m"] for role in ROLES]).mean(axis=0)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    app = "visual-localization.dust2-original"
    if args.textured:
        app += ".textured-check" if args.map_first else ".extended"
    rr.init(app, strict=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        path = Path(temp) / args.output.name
        rr.save(path, default_blueprint=layout(center, depth_flags.pop(), args.textured is not None, args.map_first))
        log_static(simulation, routes, geometry)
        if args.textured:
            from lab_dust2_assets import GLTF_TO_WORLD
            rr.log("world/geometry/textured", rr.Transform3D(mat3x3=GLTF_TO_WORLD),
                   rr.Asset3D(path=args.textured), static=True)
        log_capture(sensor, simulation, calibration, rows, routes)
        log_revisits(sensor, rows, routes)
        rr.get_data_recording().flush()
        path.replace(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
