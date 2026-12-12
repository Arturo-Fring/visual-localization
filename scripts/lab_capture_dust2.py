#!/usr/bin/env python3
"""Геометрический аудит и пилотная съёмка оригинальной Dust II в Blender 5.0."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import tempfile

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from lab_dust2_assets import GLTF_TO_WORLD, SOURCE_TO_GLTF, audit_assets
from lab_dust2_geometry import audit_layers, bounds, classify, mesh_layer, plan_routes
from uirs.geometry.camera_frames import world_from_optical
from uirs.research.free_camera import CameraSettings
from uirs.research.lab import hash_file, write_json

ROLES = ("reference", "query")


def prepare(assets, simulation, config):
    """Проверить слои, отключить вспомогательную геометрию и построить план."""
    report, groups, nav_points, physics_points, entity_surfaces = audit_assets(assets)
    scene = bpy.context.scene
    if (len(bpy.data.scenes) != 1 or len(scene.view_layers) != 1
            or scene.unit_settings.system != "METRIC" or scene.unit_settings.scale_length != 1):
        raise ValueError("Ожидалась одна метрическая сцена и один слой визуализации")
    layers = {name: bpy.data.collections[name] for name in ("VISUAL", "COLLISION", "NAVIGATION")}
    visual = [o for o in layers["VISUAL"].objects if o.type == "MESH"]
    physical, tools = classify(layers["COLLISION"].objects, groups)
    navigation = list(layers["NAVIGATION"].objects)
    # Импортёр Blender уже сменил локальные оси меша glTF. В этой
    # сохранённой сцене потеряна матрица узлов collision, но сохранены вершины.
    transform = np.eye(4)
    transform[:3, :3] = GLTF_TO_WORLD @ SOURCE_TO_GLTF @ GLTF_TO_WORLD.T
    original_bounds = np.array([bounds(obj) for obj in physical + tools])
    restored = 0
    for obj in physical + tools:
        if np.allclose(obj.matrix_world, np.eye(4), atol=1e-6):
            obj.matrix_world = Matrix(transform)
            restored += 1
        elif not np.allclose(obj.matrix_world, transform, atol=1e-6):
            raise ValueError(f"Неизвестная матрица слоя COLLISION: {obj.name}")
    report.update(restored_collision_matrices=restored,
                  loaded_collision_bounds=[original_bounds[:, 0].min(axis=0).tolist(),
                                           original_bounds[:, 1].max(axis=0).tolist()])
    if set(visual).intersection(physical + tools + navigation):
        raise ValueError("Вспомогательный меш связан с визуальной коллекцией")
    packed = sum(bool(image.packed_file) for image in bpy.data.images)
    if packed != report["exports"]["visual"]["images"]:
        raise ValueError("Количество упакованных текстур не совпадает с исходным экспортом")
    for collection in bpy.data.collections:
        collection.hide_render = collection.hide_viewport = collection != layers["VISUAL"]
    visible = set(visual)
    for obj in bpy.data.objects:
        obj.hide_render = obj not in visible
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    if any(not obj.visible_get() or obj.hide_render for obj in visual):
        raise ValueError("Визуальные меши скрыты в слое сцены")
    physical_tree, nav_tree, nav_layer, candidates, alignment = audit_layers(
        scene, depsgraph, report["exports"], visual, physical, tools, navigation, nav_points, physics_points)
    if "extended" in config:
        from lab_dust2_extended import plan_extended
        routes, selection = plan_extended(visual, physical, physical_tree, nav_tree, entity_surfaces, config)
    else:
        routes, selection = plan_routes(scene, depsgraph, visual, physical, physical_tree, nav_tree,
                                   candidates, entity_surfaces, config)
    path_points = np.concatenate([routes[role]["floor_xyz_m"] for role in ROLES])
    center = path_points.mean(axis=0)
    crop = np.array([center - (14, 14, 4), center + (14, 14, 10)])
    layers = {"visual": mesh_layer(visual, crop), "physical": mesh_layer(physical, crop),
              "navigation": nav_layer}
    np.savez_compressed(simulation / "viewer_meshes.npz",
                        **{f"{name}_{key}": values for name, result in layers.items()
                           for key, values in zip(("vertices", "triangles"), result)})
    report.update(alignment, packed_images=packed, blender=bpy.app.version_string,
                  materials=len(bpy.data.materials),
                  effective_render_source="VISUAL meshes only; analytic sun and world added",
                  route_selection=selection)
    write_json(simulation / "geometry.json", report)
    write_json(simulation / "routes.json", routes)
    return scene, visual, routes


def setup_render(scene, visual, routes, config, optics, with_depth, scratch):
    """Настроить Cycles с фиксированной оптикой и освещением поверх импорта."""
    render, lighting = config["render"], config["lighting"]
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = render["samples"]
    scene.cycles.use_denoising = True
    scene.cycles.denoising_use_gpu = False
    scene.cycles.seed = render["seed"]
    scene.cycles.max_bounces = 4
    scene.render.use_simplify = True
    scene.cycles.texture_limit_render = render["texture_limit"]
    scene.render.use_persistent_data = True
    scene.render.resolution_x, scene.render.resolution_y = optics.width, optics.height
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1
    scene.render.use_border = False
    scene.render.use_multiview = False
    scene.render.use_motion_blur = False
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1
    scene.frame_set(1)
    world = bpy.data.worlds.new("Pilot sky")
    background = world.node_tree.nodes["Background"]
    background.inputs[0].default_value = (*lighting["world_rgb_linear"], 1.)
    background.inputs[1].default_value = lighting["world_strength"]
    scene.world = world
    light = bpy.data.lights.new("Pilot sun", "SUN")
    light.energy = lighting["sun_energy"]
    light.angle = math.radians(lighting["sun_angle_deg"])
    sun = bpy.data.objects.new(light.name, light)
    sun.rotation_euler = tuple(map(math.radians, lighting["sun_rpy_deg"]))
    scene.collection.objects.link(sun)
    data = bpy.data.cameras.new("Pilot camera")
    camera = bpy.data.objects.new(data.name, data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    data.sensor_fit = "HORIZONTAL"
    data.lens = data.sensor_width / (2 * math.tan(optics.horizontal_fov / 2))
    data.clip_start, data.clip_end = optics.near_m, render["rgb_far_m"]
    scene.render.use_compositing = with_depth
    # За пределами RGB-фрустума остаётся запас под наклонные лучи и тени.
    poses = np.array([p["xyz_rpy"][:3] for role in ROLES for p in routes[role]["frames"]])
    radius = data.clip_end * math.sqrt(1 + math.tan(optics.horizontal_fov / 2)**2 *
                                       (1 + (optics.height / optics.width)**2)) + 6
    lower, upper = poses.min(axis=0)[:2] - radius, poses.max(axis=0)[:2] + radius
    for obj in visual:
        lo, hi = bounds(obj)[:, :2]
        obj.hide_render = bool(np.any(hi < lower) or np.any(lo > upper))
    if with_depth:
        scene.view_layers[0].use_pass_z = True
        nodes = bpy.data.node_groups.new("Pilot depth output", "CompositorNodeTree")
        scene.compositing_node_group = nodes
        layers = nodes.nodes.new("CompositorNodeRLayers")
        output = nodes.nodes.new("CompositorNodeOutputFile")
        output.directory = str(scratch)
        output.file_name = "z"
        output.format.media_type = "IMAGE"
        output.save_as_render = False
        output.format.file_format = "OPEN_EXR"
        output.format.color_depth = "32"
        output.file_output_items.clear()
        output.file_output_items.new("FLOAT", "Z")
        nodes.links.new(layers.outputs["Depth"], output.inputs["Z"])
        nodes.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        nodes.links.new(layers.outputs["Image"], nodes.nodes.new("NodeGroupOutput").inputs["Image"])
    return camera


def projection_error(scene, camera, transform, optics, f):
    """Сверить проекцию Blender с экспортированной матрицей K в центрах пикселей."""
    error = 0.
    for p in ((0., 0., 1.), (.4, -.25, 2.), (-.6, .3, 2.5)):
        world = transform @ [*p, 1.]
        u, v, _ = world_to_camera_view(scene, camera, Vector(world[:3]))
        expected = [f * p[0] / p[2] + (optics.width - 1) / 2,
                    f * p[1] / p[2] + (optics.height - 1) / 2]
        actual = [u * optics.width - .5, (1 - v) * optics.height - .5]
        error = max(error, float(np.max(np.abs(np.subtract(actual, expected)))))
    if error > .005:
        raise ValueError(f"Модель камеры и K расходятся на {error:.3g} px")
    return error


def depth_from_exr(path, optics):
    """Считать линейный Cycles Z и привести его к формату RGB-D проекта."""
    image = bpy.data.images.load(str(path), check_existing=False)
    if tuple(image.size) != (optics.width, optics.height):
        raise ValueError("Размер EXR расходится с калибровкой")
    pixels = np.empty(len(image.pixels), dtype=np.float32)
    image.pixels.foreach_get(pixels)
    z = pixels.reshape(optics.height, optics.width, -1)[::-1, :, 0].copy()
    bpy.data.images.remove(image)
    path.unlink()
    z[~((z > optics.near_m) & (z < optics.far_m) & np.isfinite(z))] = np.nan
    return z


def depth_check(scene, transform, z, f, optics, *, strict=True):
    """Проверить ориентирование пикселей и optical Z лучами по видимым мешам."""
    graph = bpy.context.evaluated_depsgraph_get()
    errors = []
    step = max(1, min(z.shape) // 15)
    for y in range(step, z.shape[0] - step, step):
        for x in range(step, z.shape[1] - step, step):
            if not np.isfinite(z[y, x]):
                continue
            ray = transform[:3, :3] @ [(x - (optics.width - 1) / 2) / f,
                                       (y - (optics.height - 1) / 2) / f, 1.]
            hit, pos, _, _, obj, _ = scene.ray_cast(graph, transform[:3, 3], ray, distance=optics.far_m * 1.4)
            if hit and not obj.hide_render:
                expected = float((np.asarray(pos) - transform[:3, 3]) @ transform[:3, 2])
                errors.append(abs(expected - float(z[y, x])))
    passed = len(errors) >= 12 and np.median(errors) <= .05
    if strict and not passed:
        raise ValueError("Проверка EXR по лучам не подтверждает принятую конвенцию глубины")
    return {"passed": bool(passed), "rays": len(errors), "median_abs_m": float(np.median(errors)) if errors else None,
            "p90_abs_m": float(np.quantile(errors, .9)) if errors else None,
            "within_0_10_m": int((np.asarray(errors) <= .1).sum())}


def record(scene, visual, routes, config, stage, destination, depth, frame_limit, *, strict_depth=True):
    """Сохранить RGB и опциональный depth, отделив позы и диагностику."""
    sensor, simulation = stage / "sensor", stage / "simulation"
    sensor.mkdir()
    optics = CameraSettings.from_mapping({**config["camera"], "update_hz": config["trajectory"]["capture_hz"]})
    f = optics.width / (2 * math.tan(optics.horizontal_fov / 2))
    calibration = {"K": [f, 0, (optics.width - 1) / 2, 0, f, (optics.height - 1) / 2, 0, 0, 1],
                   "D": [0.] * 5, "width": optics.width, "height": optics.height,
                   "frame": optics.optical_frame, "horizontal_fov": optics.horizontal_fov,
                   "depth_unit": "metre", "depth_convention": "optical Z, NaN invalid",
                   "near_m": optics.near_m, "far_m": optics.far_m, "update_hz": optics.update_hz}
    write_json(sensor / "camera.json", calibration)
    with tempfile.TemporaryDirectory(dir=stage) as scratch:
        camera = setup_render(scene, visual, routes, config, optics, depth, Path(scratch))
        seen = set()
        for role in ROLES:
            rows, stats, descriptor_rows = [], [], []
            for index, frame in enumerate(routes[role]["frames"][:frame_limit]):
                ident = f"{role}_{index:03d}"
                timestamp = round(index * 1e9 / optics.update_hz)
                folder = sensor / role / ident
                folder.mkdir(parents=True)
                pose = frame["xyz_rpy"]
                expected = np.asarray(world_from_optical(pose))
                optical_from_camera = np.diag([1., -1., -1., 1.])
                camera.matrix_world = Matrix(expected @ optical_from_camera)
                bpy.context.view_layer.update()
                actual = np.asarray(camera.matrix_world) @ optical_from_camera
                reprojection = projection_error(scene, camera, actual, optics, f)
                pose_error = float(np.max(np.abs(actual - expected)))
                if pose_error > 1e-5:
                    raise ValueError(f"Ошибка установки позы {ident}: {pose_error:.3g}")
                rgb = folder / "rgb.png"
                scene.render.filepath = str(rgb)
                print(f"Capture {ident}", flush=True)
                if bpy.ops.render.render(write_still=True) != {"FINISHED"}:
                    raise RuntimeError(f"Рендер прерван {ident}")
                checksum = hash_file(rgb)
                if checksum in seen and "extended" not in config:
                    raise ValueError(f"Совпадающий RGB в пилоте: {ident}")
                seen.add(checksum)
                row = {"id": ident, "stamp_ns": timestamp, "rgb": str(rgb.relative_to(sensor)),
                       "width": optics.width, "height": optics.height, "sha256": {"rgb.png": checksum}}
                stat = {"id": ident, "reprojection_max_px": reprojection, "pose_matrix_max_error": pose_error}
                if depth:
                    exr, = Path(scratch).glob("*.exr")
                    z = depth_from_exr(exr, optics)
                    depth_file = folder / "depth_m.npy"
                    np.save(depth_file, z, allow_pickle=False)
                    row.update(depth=str(depth_file.relative_to(sensor)), depth_encoding="float32 optical Z, metres",
                               valid_depth_fraction=float(np.isfinite(z).mean()))
                    row["sha256"][depth_file.name] = hash_file(depth_file)
                    stat["depth_ray_check"] = depth_check(scene, actual, z, f, optics, strict=strict_depth)
                write_json(simulation / "evaluation" / f"{ident}.json",
                           {"id": ident, "stamp_ns": timestamp, "actual_xyz_rpy": pose,
                            "T_world_optical": actual.tolist(), "route_diagnostics": {
                                key: frame[key] for key in ("slope_deg", "floor_residual_m", "nav_delta_m")}})
                rows.append(row)
                stats.append(stat)
                descriptor_rows.append({"id": ident, "stamp_ns": timestamp,
                                        "rgb": str(destination / rgb.relative_to(stage)), "rgb_sha256": checksum})
            write_json(sensor / role / "observations.json", rows)
            write_json(sensor / f"{role}.json", {"frames": descriptor_rows})
            write_json(simulation / f"{role}_checks.json", stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=ROOT.parent / "assets/dust2")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/scenarios/dust2-original-pilot.json")
    parser.add_argument("--output", type=Path, default=ROOT / ".lab/dust2/original-pilot")
    parser.add_argument("--rgb-only", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Снять только первый кадр каждого проезда")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    args.assets = args.assets.resolve()
    output = args.output.resolve()
    if Path(bpy.data.filepath).resolve() != args.assets / "dust2_layers.blend":
        parser.error("Откройте через blender -b файл dust2_layers.blend из --assets")
    if output.exists():
        parser.error("Выберите новый каталог для результата")
    config = json.loads(args.config.read_text())
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        stage = Path(temp) / "dataset"
        simulation = stage / "simulation"
        simulation.mkdir(parents=True)
        write_json(simulation / "config.json", config)
        scene, visual, routes = prepare(args.assets, simulation, config)
        if not args.plan_only:
            record(scene, visual, routes, config, stage, output, not args.rgb_only, 1 if args.smoke else None)
        write_json(stage / "status.json", {"status": "plan" if args.plan_only else "smoke" if args.smoke else "passed"})
        stage.rename(output)
    print(output, flush=True)


if __name__ == "__main__":
    main()
