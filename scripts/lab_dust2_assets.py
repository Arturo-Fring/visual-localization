"""Проверка локальных слоёв экспорта Source 2 для пилота Dust II."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import struct
from urllib.parse import unquote

import numpy as np

from uirs.research.lab import hash_file


# glTF Y-up -> Blender Z-up. Оси Blender в исходных терминах Source: Y, -X, Z.
GLTF_TO_WORLD = np.array(((1, 0, 0), (0, 0, -1), (0, 1, 0)))
SOURCE_TO_GLTF = np.array(((0, 1, 0), (0, 0, 1), (1, 0, 0))) * .0254
EXPORTS = {
    "visual": "raw/de_dust2.gltf",
    "entity_physics": "raw/de_dust2_physics.gltf",
    "empty_physics_export": "collision/world_physics.gltf",
    "world_physics": "collision/world_physics_physics.gltf",
    "navigation": "navigation/de_dust2_nav.glb",
}
TOOL_TAGS = {"npcclip", "playerclip", "csgo_grenadeclip", "sky"}


def load_export(path: Path):
    """Проверить контейнер и размеры файлов и вернуть glTF с буферами."""
    binary = None
    if path.suffix == ".glb":
        raw = path.read_bytes()
        if struct.unpack_from("<4sII", raw) != (b"glTF", 2, len(raw)):
            raise ValueError(f"Некорректный заголовок {path}")
        size, tag = struct.unpack_from("<I4s", raw, 12)
        bin_size, bin_tag = struct.unpack_from("<I4s", raw, 20 + size)
        if tag != b"JSON" or bin_tag != b"BIN\0" or size + bin_size + 28 != len(raw):
            raise ValueError(f"Некорректные блоки {path}")
        doc = json.loads(raw[20:20 + size])
        binary = memoryview(raw)[28 + size:]
    else:
        doc = json.loads(path.read_text())
    if doc["asset"]["version"] != "2.0":
        raise ValueError(f"Неподдерживаемая версия {path}")
    dependencies = [path]
    buffers = []
    for source in doc.get("buffers", []):
        if "uri" in source:
            dependency = path.parent / unquote(source["uri"])
            dependencies.append(dependency)
            buffer = np.memmap(dependency, dtype=np.uint8, mode="r")
        else:
            buffer = binary
        length = source["byteLength"]
        if buffer is None or not length <= len(buffer) <= length + (3 if "uri" not in source else 0):
            raise ValueError(f"Некорректный размер буфера {path}")
        buffers.append(buffer)
    for view in doc.get("bufferViews", []):
        if not 0 <= view.get("byteOffset", 0) <= view.get("byteOffset", 0) + view["byteLength"] <= doc["buffers"][view["buffer"]]["byteLength"]:
            raise ValueError(f"Выход bufferView за пределы буфера {path}")
    for image in doc.get("images", []):
        if "uri" in image:
            dep = path.parent / unquote(image["uri"])
            with dep.open("rb") as stream:
                if stream.read(8) != b"\x89PNG\r\n\x1a\n":
                    raise ValueError(f"Ожидалась текстура PNG {dep}")
            dependencies.append(dep)
        else:
            doc["bufferViews"][image["bufferView"]]
    return doc, buffers, dependencies


def accessor(doc, buffers, key):
    """Прочитать POSITION или индексы представления без копирования буфера."""
    acc = doc["accessors"][key]
    view = doc["bufferViews"][acc["bufferView"]]
    dtype = np.dtype({5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[acc["componentType"]])
    dim = {"VEC3": 3, "VEC2": 2, "SCALAR": 1}[acc["type"]]
    step = view.get("byteStride", dim * dtype.itemsize)
    offset = acc.get("byteOffset", 0)
    if ("sparse" in acc or acc["count"] < 1 or offset < 0 or step < dim * dtype.itemsize
            or offset + (acc["count"] - 1) * step + dim * dtype.itemsize > view["byteLength"]):
        raise ValueError(f"Некорректный accessor {key}")
    return np.ndarray((acc["count"], dim), dtype=dtype, buffer=buffers[view["buffer"]],
                      offset=view.get("byteOffset", 0) + offset, strides=(step, dtype.itemsize))


def audit_assets(root: Path):
    """Сверить индексы, метаданные групп, масштаб и точки NAV/GLB."""
    report = {"exports": {}, "sha256": {}}
    physics_groups = {}
    nav_points = None
    physics_points = {}
    entity_surfaces = []
    for layer, relpath in EXPORTS.items():
        doc, buffers, files = load_export(root / relpath)
        mesh_counts = []
        for mesh in doc.get("meshes", []):
            count = 0
            for primitive in mesh["primitives"]:
                positions = accessor(doc, buffers, primitive["attributes"]["POSITION"])
                indices = accessor(doc, buffers, primitive["indices"])
                if (primitive.get("mode", 4) != 4 or len(indices) % 3 or indices.max() >= len(positions)
                        or not np.isfinite(positions).all()):
                    raise ValueError(f"Повреждённые треугольники {relpath} / {mesh.get('name')}")
                count += len(indices) // 3
            mesh_counts.append(count)
        nodes = [node for node in doc.get("nodes", []) if "mesh" in node]
        entry = {"mesh_nodes": len(nodes), "triangles": sum(mesh_counts[node["mesh"]] for node in nodes),
                 "images": len(doc.get("images", [])), "materials": len(doc.get("materials", []))}
        if layer in {"world_physics", "navigation"}:
            for node in nodes:
                matrix = np.asarray(node["matrix"]).reshape(4, 4).T
                if not np.allclose(matrix[:3, :3], SOURCE_TO_GLTF) or np.any(matrix[:3, 3]):
                    raise ValueError(f"Изменилась экспортная система координат {relpath}")
        if layer == "entity_physics":
            entry["classes"] = dict(Counter(node["name"] for node in nodes))
            entry["physical_entities"] = []
            for node in nodes:
                if node["name"] not in {"func_brush", "prop_physics_multiplayer"}:
                    continue
                transform = np.asarray(node["matrix"]).reshape(4, 4).T
                rotation, translation = (GLTF_TO_WORLD @ transform[:3, :3],
                                         GLTF_TO_WORLD @ transform[:3, 3])
                for primitive in doc["meshes"][node["mesh"]]["primitives"]:
                    xyz = accessor(doc, buffers, primitive["attributes"]["POSITION"]) @ rotation.T + translation
                    faces = accessor(doc, buffers, primitive["indices"]).reshape(-1, 3)
                    entity_surfaces.append((xyz, faces))
                    entry["physical_entities"].append({
                        "name": node["name"], "bounds": [xyz.min(axis=0).tolist(), xyz.max(axis=0).tolist()]})
        if layer == "world_physics":
            groups = []
            for node in nodes:
                extras = node["extras"]
                tags = set(extras["InteractAs"])
                kind = "game_limits" if tags & TOOL_TAGS else "physical"
                points = physics_points.setdefault(kind, [])
                for primitive in doc["meshes"][node["mesh"]]["primitives"]:
                    xyz = accessor(doc, buffers, primitive["attributes"]["POSITION"])
                    points.extend(xyz[::max(1, len(xyz) // 25)] @ (GLTF_TO_WORLD @ SOURCE_TO_GLTF).T)
                groups.append(dict(name=node["name"], kind=kind, triangles=mesh_counts[node["mesh"]],
                                   **extras))
                physics_groups.setdefault(node["name"], kind)
                if physics_groups[node["name"]] != kind:
                    raise ValueError(f"Неоднозначная метка коллизии {node['name']}")
            entry["groups"] = groups
        if layer == "navigation":
            nav = root / "navigation/de_dust2.nav"
            raw = nav.read_bytes()
            magic, version = struct.unpack_from("<II", raw)
            if magic != 0xFEEDFACE or version != 36:
                raise ValueError("Ожидался оригинальный CS2 NAV v36")
            files.append(nav)
            points = np.vstack([accessor(doc, buffers, primitive["attributes"]["POSITION"])
                                for primitive in doc["meshes"][0]["primitives"]])
            sample = np.unique(points, axis=0)[::17]
            matches = sum(point.astype("<f4").tobytes() in raw for point in sample)
            if matches != len(sample):
                raise ValueError("Координаты GLB расходятся с исходным NAV")
            entry.update(raw_nav_version=version, raw_nav_matches=matches)
            nav_points = points @ (GLTF_TO_WORLD @ SOURCE_TO_GLTF).T
        report["exports"][layer] = entry
        for file in files:
            key = str(file.relative_to(root))
            if key not in report["sha256"]:
                report["sha256"][key] = hash_file(file)
    for name in ("dust2_layers.blend", "dust2_original.blend"):
        if (root / name).is_file():
            report["sha256"][name] = hash_file(root / name)
    report["source_unit_to_m"] = .0254
    report["source_to_world"] = (GLTF_TO_WORLD @ SOURCE_TO_GLTF).tolist()
    report["original_blend_present"] = (root / "dust2_original.blend").is_file()
    return report, physics_groups, nav_points, physics_points, entity_surfaces
