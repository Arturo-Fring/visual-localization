#!/usr/bin/env python3
"""Импорт фиксированной фанатской площадки A в локальную сцену Gazebo Classic."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import collada
from collada import material, scene, source
import numpy as np
from PIL import Image


SHA256 = "77de8d4815005de52eaa84d8bf5fe909323456e8f492453fae9c0684bf69ab98"


def z_up(points):
    """Перевести координаты glTF в систему мира Gazebo."""
    return points[..., [0, 2, 1]] * [1, -1, 1]


def array(doc, binary, index):
    """Прочитать обычный или перемежающийся атрибут фиксированного GLB."""
    a = doc["accessors"][index]
    view = doc["bufferViews"][a["bufferView"]]
    dtype = np.dtype({5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]])
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
    return np.ndarray((a["count"], width), dtype, binary,
                      offset=view.get("byteOffset", 0) + a.get("byteOffset", 0),
                      strides=(view.get("byteStride", width * dtype.itemsize), dtype.itemsize))


def mesh_material(dae, doc, binary, mat, folder):
    """Сохранить основной цвет в COLLADA, распаковать используемые текстуры."""
    pbr = mat["pbrMetallicRoughness"]
    params = []
    diffuse = tuple(pbr.get("baseColorFactor", [1, 1, 1, 1]))
    if "baseColorTexture" in pbr:
        texture = doc["textures"][pbr["baseColorTexture"]["index"]]
        image = doc["images"][texture["extensions"]["EXT_texture_webp"]["source"]]
        buf = doc["bufferViews"][image["bufferView"]]
        offset = buf.get("byteOffset", 0)
        png = folder / (image["name"] + ".png")
        if not png.exists():
            with Image.open(io.BytesIO(binary[offset:offset + buf["byteLength"]])) as img:
                img.convert("RGB").save(png)
        image_ref = material.CImage("base_image", png.name)
        dae.images.append(image_ref)
        surf = material.Surface("surface", image_ref)
        sampler = material.Sampler2D("sampler", surf)
        params = [surf, sampler]
        diffuse = material.Map(sampler, "CHANNEL0")
    effect = material.Effect("effect", params, "lambert", diffuse=diffuse, double_sided=True)
    dae.effects.append(effect)
    mat_ref = material.Material("mat", mat["name"], effect)
    dae.materials.append(mat_ref)
    return scene.MaterialNode("M", mat_ref, [("CHANNEL0", "TEXCOORD", "0")])


def convert_mesh(doc, binary, node, folder):
    """Записать один меш с запечённым переносом узла в метрах."""
    mesh = doc["meshes"][node["mesh"]]
    prim, = mesh["primitives"]
    attrs = prim["attributes"]
    pos = z_up(array(doc, binary, attrs["POSITION"]) + node.get("translation", [0, 0, 0]))
    normal = z_up(array(doc, binary, attrs["NORMAL"]))
    uv = array(doc, binary, attrs["TEXCOORD_0"]).copy()
    uv[:, 1] = 1 - uv[:, 1]
    inds = array(doc, binary, prim["indices"]).reshape(-1)
    dae = collada.Collada()
    dae.assetInfo.upaxis = "Z_UP"
    dae.assetInfo.unitname, dae.assetInfo.unitmeter = "meter", 1.0
    sources = [source.FloatSource("pos", pos.flatten(), ("X", "Y", "Z")),
               source.FloatSource("norm", normal.flatten(), ("X", "Y", "Z")),
               source.FloatSource("uv", uv.flatten(), ("S", "T"))]
    geom = collada.geometry.Geometry(dae, "geom", node["name"], sources)
    inputs = source.InputList()
    inputs.addInput(0, "VERTEX", "#pos")
    inputs.addInput(1, "NORMAL", "#norm")
    inputs.addInput(2, "TEXCOORD", "#uv", set="0")
    # Gazebo Classic считает шаг индексов по семантикам, даже если offset совпадает.
    geom.primitives.append(geom.createTriangleSet(np.repeat(inds, 3), inputs, "M"))
    dae.geometries.append(geom)
    mat = mesh_material(dae, doc, binary, doc["materials"][prim["material"]], folder)
    part = scene.Node("object", [scene.GeometryNode(geom, [mat])])
    dae.scene = scene.Scene("Scene", [part])
    dae.scenes.append(dae.scene)
    path = folder / (node["name"] + ".dae")
    dae.write(str(path))
    return path, len(inds) // 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = args.glb.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        parser.error("Нужен GLB из зафиксированной ревизии площадки A")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    folder = output / "meshes"
    folder.mkdir()
    length, = struct.unpack_from("<I", data, 12)
    doc = json.loads(data[20:20 + length])
    binary = memoryview(data)[28 + length:]
    world = ET.Element("sdf", version="1.6")
    w = ET.SubElement(world, "world", name="dust2")
    light = ET.SubElement(w, "light", type="directional", name="sun")
    ET.SubElement(light, "direction").text = "-0.4 0.3 -0.8"
    ET.SubElement(light, "diffuse").text = "0.95 0.95 0.9 1"
    model = ET.SubElement(w, "model", name="dust2_a")
    ET.SubElement(model, "static").text = "true"
    link = ET.SubElement(model, "link", name="architecture")
    markers, report = {}, []
    for node in doc["nodes"]:
        if node["name"].startswith("NAV_"):
            markers[node["name"]] = z_up(np.array(node.get("translation", [0, 0, 0]))).tolist()
        if "mesh" not in node:
            continue
        path, triangles = convert_mesh(doc, binary, node, folder)
        collision = not node.get("extras", {}).get("nocollide")
        for kind in (["visual", "collision"] if collision else ["visual"]):
            part = ET.SubElement(link, kind, name=kind + "_" + path.stem)
            mesh = ET.SubElement(ET.SubElement(part, "geometry"), "mesh")
            ET.SubElement(mesh, "uri").text = path.as_uri()
        report.append({"mesh": path.name, "triangles": triangles, "collision": collision})
    world_path = output / "dust2.world"
    ET.indent(world)
    ET.ElementTree(world).write(world_path, encoding="utf-8", xml_declaration=True)
    (output / "conversion.json").write_text(json.dumps({
        "sha256": SHA256, "meshes": report, "markers_m": markers,
        "meters_per_source_meter": 1.0, "collada_index_offsets": [0, 1, 2]}, indent=2))
    cfg = {"scene_id": "dust2_a", "width": 320, "height": 240, "horizontal_fov": 1.22,
           "minimum_world_models": 1, "model_paths": [], "resource_paths": [str(folder)],
           "camera_xy_limit_m": 70, "world_path": str(world_path),
           "world_sha256": hashlib.sha256(world_path.read_bytes()).hexdigest(),
           "views": [{"id": name, "pose": pose} for name, pose in (
               ("site_north", [0, 0, 0.55, 0, 0, 1.57]),
               ("long_east", [-50, 10, 0.55, 0, 0, 0]),
               ("ramp_south", [13, -13, 0.55, 0, 0.18, -1.57]))]}
    (output / "camera.json").write_text(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    main()
