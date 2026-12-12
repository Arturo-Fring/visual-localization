"""Геометрическая проверка маршрутов Dust II в фоновом Blender."""
from __future__ import annotations

from collections import Counter
import math
import re

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

DOWN = (0, 0, -1)
BOX_FACES = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6),
             (0, 2, 6, 4), (1, 5, 7, 3)]


def bounds(obj):
    """Преобразовать углы локальных габаритов в мировую систему."""
    points = np.array([obj.matrix_world @ Vector(v) for v in obj.bound_box])
    return np.array([points.min(axis=0), points.max(axis=0)])


def mesh_arrays(obj):
    """Получить массив вершин и треугольников в системе Blender world."""
    mesh = obj.data
    mesh.calc_loop_triangles()
    vertices = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    triangles = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
    mesh.vertices.foreach_get("co", vertices.ravel())
    mesh.loop_triangles.foreach_get("vertices", triangles.ravel())
    transform = np.array(obj.matrix_world)
    return (vertices @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32), triangles


def mesh_layer(objects, crop=None):
    """Собрать треугольники слоя, оставив в кропе пересекающие его границы."""
    vertices, triangles = [], []
    offset = 0
    for obj in objects:
        if crop is not None:
            bbox = bounds(obj)
            if np.any(bbox[0] > crop[1]) or np.any(bbox[1] < crop[0]):
                continue
        xyz, faces = mesh_arrays(obj)
        if crop is not None:
            pts = xyz[faces]
            keep = ((pts.max(axis=1) >= crop[0]) & (pts.min(axis=1) <= crop[1])).all(axis=1)
            used, inverse = np.unique(faces[keep], return_inverse=True)
            xyz, faces = xyz[used], inverse.reshape(-1, 3)
        if len(faces):
            vertices.append(xyz)
            triangles.append(faces + offset)
            offset += len(xyz)
    return np.concatenate(vertices), np.concatenate(triangles)


def tree(layer):
    """Построить BVH мировых треугольников."""
    return BVHTree.FromPolygons(*[array.tolist() for array in layer], all_triangles=True)


def layer_stats(objects):
    """Сосчитать меши/вершины и измерить границы загруженного слоя."""
    extents = np.array([bounds(obj) for obj in objects])
    return {"mesh_nodes": len(objects), "vertices": sum(len(o.data.vertices) for o in objects),
            "triangles": sum(len(o.data.polygons) for o in objects),
            "bounds": [extents[:, 0].min(axis=0).tolist(), extents[:, 1].max(axis=0).tolist()]}


def audit_layers(scene, depsgraph, exports, visual, physical, tools, nav, expected_nav, expected_physics):
    """Численно связать NAV и открытые поверхности в общей системе координат."""
    layers = {"visual": layer_stats(visual), "world_physics": layer_stats(physical + tools),
              "navigation": layer_stats(nav)}
    for name, stats in layers.items():
        for key in (("mesh_nodes",) if name == "visual" else ("mesh_nodes", "triangles")):
            if stats[key] != exports[name][key]:
                raise ValueError(f"Меши .blend и экспорта расходятся: {name}/{key}")
    layers["visual"]["export_triangle_delta"] = exports["visual"]["triangles"] - layers["visual"]["triangles"]
    nav_layer = mesh_layer(nav)
    nav_tree = tree(nav_layer)
    errors = [nav_tree.find_nearest(p)[-1] for p in expected_nav[::17]]
    if max(errors) > .0001:
        raise ValueError("Преобразование NAV -> Blender не подтверждено")
    physical_layer = mesh_layer(physical)
    physical_tree = tree(physical_layer)
    tool_tree = tree(mesh_layer(tools))
    source_errors = {key: max(bvh.find_nearest(p)[-1] for p in expected_physics[key])
                     for key, bvh in (("physical", physical_tree), ("game_limits", tool_tree))}
    if max(source_errors.values()) > .0001:
        raise ValueError(f"Меши коллизий расходятся с экспортом: {source_errors}")
    xyz, faces = nav_layer
    tris = xyz[faces]
    area = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    rng = np.random.default_rng(42)
    selected = tris[rng.choice(len(tris), size=512, p=area / area.sum())]
    weights = rng.dirichlet([1, 1, 1], size=512)
    points = (selected * weights[:, :, None]).sum(axis=1)
    samples = []
    for p in points:
        origin = p + (0, 0, .35)
        hit, _, _, _ = physical_tree.ray_cast(origin, DOWN, 1.05)
        found, vis, _, _, _, _ = scene.ray_cast(depsgraph, origin, DOWN, distance=1.05)
        samples.append([float(p[2]), None if hit is None else hit.z, vis.z if found else None])
    stats = {}
    for key, i, j in [("nav_physical", 0, 1), ("nav_visual", 0, 2), ("physical_visual", 1, 2)]:
        errors_m = np.array([abs(row[i] - row[j]) for row in samples
                             if row[i] is not None and row[j] is not None])
        if not len(errors_m):
            raise ValueError(f"Нет совпадающих проб {key}")
        stats[key] = {"hits": len(errors_m), "within_0_10_m": int((errors_m <= .1).sum()),
                      "median_abs_m": float(np.median(errors_m)), "p95_abs_m": float(np.quantile(errors_m, .95)),
                      "max_abs_m": float(errors_m.max())}
    signed_deltas = [row[0] - row[1] for row in samples if row[1] is not None]
    if stats["physical_visual"]["within_0_10_m"] < .90 * len(samples):
        raise ValueError(f"Глобальные пробы физики и визуального слоя расходятся: {stats}")
    return physical_tree, nav_tree, nav_layer, points, {
        "blender_layers": layers, "nav_glb_blend_max_error_m": max(errors),
        "area_weighted_samples": len(samples), "downward_ray_comparison": stats,
        "med_signed_nav_minus_physical_m": float(np.median(signed_deltas)),
        "physical_game_limits": layer_stats(tools), "collision_gltf_blend_max_error_m": source_errors,
        "collision_gltf_control_points": {key: len(p) for key, p in expected_physics.items()},
    }


def classify(objects, groups):
    """Найти категории коллизий по сохранённому имени экспортированной группы."""
    layers = {"physical": [], "game_limits": []}
    for obj in objects:
        key = re.sub(r"\.\d{3,}$", "", obj.name)
        layers[groups[key]].append(obj)
    return layers["physical"], layers["game_limits"]


def box_tree(lower, upper):
    """Задать консервативный объём корпуса или его прохода между отсчётами."""
    lo, hi = np.asarray(lower), np.asarray(upper)
    corners = [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    return BVHTree.FromPolygons(corners, BOX_FACES)


def intersects_slab(bvh, vertices, box):
    """Проверить пересечение граней и треугольники целиком внутри объёма."""
    lo, hi = box
    return bool(bvh.overlap(box_tree(lo, hi)) or np.any(((vertices >= lo) & (vertices <= hi)).all(axis=1)))


def trajectory_xy(center, angle, role, count, length):
    """Два сглаженных проезда со своим поперечным профилем и порядком посещения."""
    t = np.linspace(0, 1, count)
    along = length * (t - .5)
    if role == "reference":
        sideways = -.38 + .22 * np.sin(2 * np.pi * t)
    else:
        along = -.91 * along + .19
        sideways = .44 + .24 * np.cos(2 * np.pi * t + .5)
    axis = np.array([math.cos(angle), math.sin(angle)])
    lateral = np.array([-axis[1], axis[0]])
    return center[:2] + along[:, None] * axis + sideways[:, None] * lateral


def inspect_route(xy, z_hint, physical, nav, robot, *, nav_delta_limit=.10, probe=None):
    """Проверить опору по сетке 3×3 и построить swept-объёмы габарита."""
    half = robot["footprint_radius_m"] + robot["tracking_margin_m"]
    slope_limit = math.tan(math.radians(robot["slope_deg"]))
    offsets = [(x, y) for x in (-half, 0, half) for y in (-half, 0, half)]
    design = np.array([[x, y, 1] for x, y in offsets])
    fit = np.linalg.pinv(design)
    poses, boxes, diagnostics = [], [], []

    def reject(reason, position, **values):
        if probe is not None:
            probe.update(reason=reason,xyz=[float(x) for x in position],**values)
        return None,reason

    for index,(x,y) in enumerate(xy):
        if nav is None:
            z = z_hint[index]
        else:
            nav_hit, _, _, _ = nav.ray_cast((x,y,z_hint+.45),DOWN,.9)
            if nav_hit is None:
                return reject("outside_local_nav",(x,y,z_hint))
            z = nav_hit.z
        support = []
        for dx, dy in offsets:
            hit, normal, _, _ = physical.ray_cast((x + dx, y + dy, z + .22), DOWN, max(.45, .22 + nav_delta_limit + .04))
            if hit is None or abs(normal.z) < math.cos(math.radians(robot["slope_deg"])):
                return reject("floor_missing_or_steep",(x+dx,y+dy,z),
                              hit_z_m=None if hit is None else hit.z,
                              slope_deg=None if hit is None else math.degrees(math.acos(min(1.,abs(normal.z)))))
            support.append(hit.z)
        a, b, level = fit @ support
        rough = float(max(abs(design @ [a, b, level] - support)))
        slope = math.hypot(a, b)
        nav_delta = abs(support[4] - z)
        if slope > slope_limit or rough > robot["max_floor_residual_m"] or nav_delta > nav_delta_limit:
            return reject("floor_slope_step_or_nav_mismatch",(x,y,z),
                          slope_deg=math.degrees(math.atan(slope)),roughness_m=rough,guide_delta_m=nav_delta)
        if poses:
            spacing = math.hypot(x - poses[-1][0], y - poses[-1][1])
            if abs(support[4] - poses[-1][2]) > slope_limit * spacing + .012:
                return reject("longitudinal_step",(x,y,z),delta_m=abs(support[4]-poses[-1][2]))
        poses.append([float(x), float(y), support[4]])
        diagnostics.append({"slope_deg": math.degrees(math.atan(slope)), "floor_residual_m": rough,
                            "nav_delta_m": nav_delta})
        boxes.append((np.array((x - half, y - half, max(support) + robot["floor_clearance_m"])),
                      np.array((x + half, y + half, max(support) + robot["body_height_m"]))))
    # Нижняя граница берётся по меньшему полу, верхняя по большему.
    swept = [(np.minimum(a[0], b[0]), np.maximum(a[1], b[1])) for a, b in zip(boxes, boxes[1:])]
    for lo,hi in swept:
        if physical.overlap(box_tree(lo,hi)):
            return reject("physical_intersection",(lo+hi)/2,
                          bounds_m=[lo.tolist(),hi.tolist()])
    return (np.asarray(poses), swept, diagnostics), ""


def plan_routes(scene, depsgraph, visual, world_objects, physical, nav, candidates, entity_surfaces, config):
    """Найти короткую пару проездов и независимо проверить видимые препятствия."""
    spec = config["trajectory"]
    step = spec["checks_per_capture_interval"]
    count = (spec["frames"] - 1) * step + 1
    roles = ("reference", "query")
    rejects = Counter()
    props = [(tree(layer), layer[0]) for layer in entity_surfaces]
    preferred = spec["preferred_xyz_m"]
    centers = sorted([*candidates], key=lambda p: np.linalg.norm(p - preferred))
    for center in centers:
        for angle_deg in spec["route_angles_deg"]:
            angle = math.radians(angle_deg)
            planned = {}
            for role in roles:
                xy = trajectory_xy(center, angle, role, count, spec["length_m"])
                result, reason = inspect_route(xy, float(center[2]), physical, nav, config["robot"])
                if result is None:
                    rejects[reason] += 1
                    break
                planned[role] = result
            if len(planned) != 2:
                continue
            all_poses = np.concatenate([r[0] for r in planned.values()])
            crop = np.array([all_poses.min(axis=0) - (1.2, 1.2, .4),
                             all_poses.max(axis=0) + (1.2, 1.2, 1.2)])
            swept_boxes = [box for result in planned.values() for box in result[1]]
            if any(intersects_slab(bvh, vertices, box) for bvh, vertices in props for box in swept_boxes):
                rejects["entity_intersection"] += 1
                continue
            world_vertices, _ = mesh_layer(world_objects, crop)
            if any(((world_vertices >= lo) & (world_vertices <= hi)).all(axis=1).any()
                   for lo, hi in swept_boxes):
                rejects["contained_physical_surface"] += 1
                continue
            visual_layer = mesh_layer(visual, crop)
            visual_tree = tree(visual_layer)
            if any(intersects_slab(visual_tree, visual_layer[0], box) for box in swept_boxes):
                rejects["visual_intersection"] += 1
                continue
            output = {}
            for role, (positions, swept, checks) in planned.items():
                frames = []
                floor_error = []
                for i, p in enumerate(positions):
                    found, hit, _, _, _, _ = scene.ray_cast(depsgraph, p + (0, 0, .22), DOWN, distance=.44)
                    floor_error.append(abs(hit.z - p[2]) if found else float("inf"))
                    if i % step == 0:
                        phase = i / (count - 1)
                        yaw = spec["look_yaw_deg"][role] + spec["yaw_sweep_deg"] * math.sin(math.pi * phase)
                        frames.append({"xyz_rpy": [*p[:2], p[2] + config["robot"]["camera_height_m"],
                                                   0., math.radians(spec["pitch_down_deg"]), math.radians(yaw)],
                                       **checks[i]})
                speed = np.max(np.linalg.norm(np.diff(positions, axis=0), axis=1)) * step * spec["capture_hz"]
                if speed > config["robot"]["max_speed_mps"] or max(floor_error) > .10:
                    rejects["visual_floor_or_speed"] += 1
                    break
                output[role] = {
                    "frames": frames, "floor_xyz_m": positions.tolist(), "swept_segments": len(swept),
                    "max_speed_mps": float(speed),
                    "max_yaw_speed_radps": math.radians(spec["yaw_sweep_deg"]) * math.pi * spec["capture_hz"] / (spec["frames"] - 1),
                    "length_m": float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum()),
                    "max_visual_physical_floor_delta_m": max(floor_error),
                    **{f"max_{key}": max(c[key] for c in checks) for key in checks[0]},
                }
            if len(output) == 2:
                return output, {"center_nav_xyz_m": center.tolist(), "route_angle_deg": angle_deg,
                                "rejected_candidates": dict(rejects)}
    raise RuntimeError(f"Не найдена пара допустимых проездов: {dict(rejects)}")
