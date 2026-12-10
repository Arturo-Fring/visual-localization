#!/usr/bin/env python3
"""Разметка существующего фанатского сектора Dust II A в Rerun."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image
import rerun as rr
import rerun.blueprint as bp

from lab_rerun import ROOT, BLUE, GRAY, INK, ORANGE, WHITE, log_camera, xy

ANNOTATIONS = ROOT / "configs/visualization/dust2-a-callouts.json"
# Rerun world = (gltf.x, -gltf.z, gltf.y).
GLTF_TO_WORLD = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]


def viewer_glb(source, expected_hash):
    """Адаптировать текстуры WebP для glTF-загрузчика Rerun.

    Геометрия, UV, преобразования узлов и исходная разметка сохраняются.
    Текстуры предварительного просмотра ограничены 1024 пикселями по стороне.
    """
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ValueError("Разметка привязана к другой ревизии GLB")
    json_size, = struct.unpack_from("<I", raw, 12)
    model = json.loads(raw[20:20+json_size])
    original = memoryview(raw)[28+json_size:]
    converted = set()
    replacements = {}
    for texture in model["textures"]:
        extensions = texture.get("extensions", {})
        webp = extensions.pop("EXT_texture_webp", None)
        if webp is None:
            continue
        if not extensions:
            texture.pop("extensions")
        idx = webp["source"]
        texture["source"] = idx
        if idx in converted:
            continue
        image = model["images"][idx]
        view_id = image["bufferView"]
        view = model["bufferViews"][view_id]
        start = view.get("byteOffset", 0)
        out = io.BytesIO()
        with Image.open(io.BytesIO(original[start:start+view["byteLength"]])) as tex:
            tex.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            if "A" in tex.getbands() or "_nor" in image["name"]:
                tex.save(out, "PNG", compress_level=3)
                mime = "image/png"
            else:
                tex.convert("RGB").save(out, "JPEG", quality=91)
                mime = "image/jpeg"
        replacements[view_id] = out.getvalue()
        image["mimeType"] = mime
        converted.add(idx)
    binary = bytearray()
    for i, view in enumerate(model["bufferViews"]):
        start, length = view.get("byteOffset", 0), view["byteLength"]
        chunk = replacements.get(i, original[start:start+length])
        view.update(byteOffset=len(binary), byteLength=len(chunk))
        binary += chunk
        binary += bytes(-len(binary) % 4)
    for key in ("extensionsUsed", "extensionsRequired"):
        if key in model:
            model[key] = [name for name in model[key] if name != "EXT_texture_webp"]
    model["buffers"][0]["byteLength"] = len(binary)
    data = json.dumps(model, separators=(",", ":")).encode()
    data += b" " * (-len(data) % 4)
    header = struct.pack("<4sII", b"glTF", 2, 28+len(data)+len(binary))
    return b"".join((header, struct.pack("<I4s", len(data), b"JSON"), data,
                     struct.pack("<I4s", len(binary), b"BIN\0"), binary))


def plan_view(name, candidates=False):
    contents = ["+ /plan/outline/**", "+ /plan/callouts/**", "+ /plan/survey/**", "+ /plan/scale/**"]
    if candidates:
        contents.append("+ /plan/uncertified/**")
    return bp.Spatial2DView(name=name, origin="/plan", contents=contents, background=WHITE,
                            visual_bounds=bp.VisualBounds2D(x_range=[-70, 25], y_range=[-22, 43]))


def blueprint(has_capture, start_3d=False):
    tabs = [plan_view("Annotated plan"), plan_view("Candidate passages"),
            bp.Spatial3DView(name="Textured scene", origin="/world",
                             contents=["+ /world/**", "- /world/uncertified/**"],
                             background=WHITE, line_grid=False,
                             eye_controls=bp.EyeControls3D(position=[-27, -22, 104],
                                                           look_target=[-23, -10, 0], eye_up=[0, 1, 0])),
            bp.Spatial3DView(name="Scene and candidate passages", origin="/world", background=WHITE,
                             line_grid=False,
                             eye_controls=bp.EyeControls3D(position=[-27, -22, 104],
                                                           look_target=[-23, -10, 0], eye_up=[0, 1, 0]))]
    contents = [bp.Tabs(*tabs, name="Dust II-inspired A sector", active_tab=2 if start_3d else 0),
                bp.TextDocumentView(name="Survey and scope", origin="/survey/notes")]
    if has_capture:
        contents[1] = bp.Vertical(
            bp.Spatial2DView(name="Survey RGB", origin="/survey/rgb"),
            bp.Tabs(bp.Spatial2DView(name="Optical depth", origin="/survey/depth"),
                    contents[1]), row_shares=[1, 1],
        )
    return bp.Blueprint(bp.Horizontal(*contents, column_shares=[2.5, 1]),
                        bp.TimePanel(timeline="capture", state="collapsed", play_state="paused"),
                        bp.SelectionPanel(expanded=False), bp.BlueprintPanel(state="collapsed"), auto_layout=False, auto_views=False)


def log_plan(annotation, outlines):
    colors = {"main": (118, 125, 128), "structures": (169, 178, 183),
              "upper": (156, 122, 70), "lower": BLUE, "ramp": BLUE}
    for name, rings in outlines.items():
        rr.log(f"plan/outline/{name}", rr.LineStrips2D(
            [[xy(p) for p in ring] for ring in rings], colors=colors[name], radii=.085), static=True)
    markers = annotation["markers_xyz_m"]
    for entry in annotation["callouts"]:
        marker = entry["marker"]
        label_position = xy(entry["label_xy_m"])
        point = xy(markers[marker])
        rr.log(f"plan/callouts/{marker}/leader", rr.LineStrips2D([[point, label_position]],
               colors=GRAY, radii=.06), static=True)
        rr.log(f"plan/callouts/{marker}/anchor", rr.Points2D([point], colors=INK, radii=.23), static=True)
        rr.log(f"plan/callouts/{marker}/name", rr.Points2D([label_position], colors=INK, radii=0.,
               labels=[entry["label"]], show_labels=True), static=True)
        pos = np.asarray(markers[marker], dtype=float)
        pos[2] += .35
        rr.log(f"world/callouts/{marker}", rr.Points3D([pos], colors=ORANGE, radii=.28,
               labels=[entry["label"]], show_labels=True), static=True)
    for name, ids in annotation["candidate_traces"].items():
        points = np.asarray([markers[key] for key in ids], dtype=float)
        rr.log(f"plan/uncertified/{name}", rr.LineStrips2D([[xy(p) for p in points]],
               colors=BLUE, radii=.17), static=True)
        points[:, 2] += .18
        rr.log(f"world/uncertified/{name}", rr.LineStrips3D([points], colors=BLUE, radii=.19), static=True)
    stairs = [markers[key] for key in annotation["stairs_gap"]]
    rr.log("plan/uncertified/stairs_gap", rr.LineStrips2D([[xy(p) for p in stairs]],
           colors=ORANGE, radii=.22), static=True)
    for view in annotation["rgbd_capture"]:
        pose = view["xyz_rpy_m_rad"]
        x, y = xy(pose)
        yaw = pose[5]
        rr.log(f"plan/survey/{view['id']}", rr.Arrows2D(origins=[[x, y]],
               vectors=[[2*np.cos(yaw), -2*np.sin(yaw)]], colors=ORANGE, radii=.18), static=True)
    rr.log("plan/scale/10_m", rr.LineStrips2D([[(-57, 34), (-47, 34)]], colors=INK, radii=.19,
           labels=["10 m"], show_labels=True), static=True)


def log_capture(root, annotation):
    experiment = json.loads((root / "config.json").read_text())
    world = Path(experiment["world_path"])
    provenance = json.loads((world.parent / "conversion.json").read_text())
    if (provenance.get("collada_index_offsets") != [0, 1, 2]
            or provenance["sha256"] != annotation["source_glb_sha256"]
            or hashlib.sha256(world.read_bytes()).hexdigest() != experiment["world_sha256"]):
        raise ValueError("RGB-D запись выполнена до исправления индексов COLLADA или в другой сцене")
    calibration = json.loads((root / "camera.json").read_text())
    records = json.loads((root / "observations.json").read_text())
    expected = {v["id"]: v["xyz_rpy_m_rad"] for v in annotation["rgbd_capture"]}
    for index, record in enumerate(records):
        key = record["id"]
        pose = json.loads((root / "evaluation" / f"{key}.json").read_text())
        if not np.allclose(pose["actual_xyz_rpy"], expected[key], atol=.002):
            raise ValueError(f"Изменилась поза съёмки {key}")
        rgb, depth = (root / record[field] for field in ("rgb", "depth"))
        for path, digest_key in [(rgb, "rgb.png"), (depth, "depth_m.npy")]:
            if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"][digest_key]:
                raise ValueError(f"Изменена запись {path}")
        entity = f"world/survey/{key}"
        log_camera(entity, calibration, np.asarray(pose["T_world_optical"]), static=True, scale=.8)
        rr.log(entity + "/camera", rr.EncodedImage(path=rgb), static=True)
        rr.set_time("capture", sequence=index)
        rr.log("survey/rgb", rr.EncodedImage(path=rgb))
        rr.log("survey/depth", rr.DepthImage(np.load(depth), meter=1., colormap="Viridis"))
        rr.log("survey/notes", rr.TextDocument(
               f"**{key}**\n\nRGB-D survey snapshot. Camera arrows mark acquisition positions. "
               f"Valid depth: {record['valid_depth_fraction']:.1%}.\n\n"
               "The model marks familiar A-sector positions. Candidate passages have no youBot certification.",
               media_type=rr.MediaType.MARKDOWN))
    rr.reset_time()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb", type=Path)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--start-3d", action="store_true", help="Открыть текстурированную сцену первой")
    parser.add_argument("--outlines", type=Path, default=ROOT / ".lab/rerun/dust2-outlines.json")
    parser.add_argument("--output", type=Path, default=ROOT / ".lab/rerun/dust2-a.rrd")
    args = parser.parse_args()
    annotation = json.loads(ANNOTATIONS.read_text())
    glb = viewer_glb(args.glb, annotation["source_glb_sha256"])
    outlines = json.loads(args.outlines.read_text())
    rr.init("visual-localization.dust2-a", strict=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    rr.save(args.output, default_blueprint=blueprint(args.capture is not None, args.start_3d))
    rr.log("world", rr.ViewCoordinates.RFU, static=True)
    rr.log("world/scene", rr.Transform3D(mat3x3=GLTF_TO_WORLD),
           rr.Asset3D(contents=glb, media_type=rr.MediaType.GLB), static=True)
    log_plan(annotation, outlines)
    if args.capture:
        log_capture(args.capture, annotation)
    else:
        rr.log("survey/notes", rr.TextDocument("Candidate passages are unverified. "
               "The source model covers the A sector. Camera arrows mark the pilot survey positions."), static=True)
    rr.get_data_recording().flush()
    print(args.output)


if __name__ == "__main__":
    main()
