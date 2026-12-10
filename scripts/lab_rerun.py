#!/usr/bin/env python3
"""Экспорт измеренного Small House replay в штатную рабочую область Rerun."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import rerun as rr
import rerun.blueprint as bp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from apps.replay.server import Bundle, DEMO
from uirs.geometry.camera_frames import world_from_optical

INK = (38, 48, 57)
BLUE = (31, 92, 145)
GREEN = (18, 117, 98)
ORANGE = (180, 90, 43)
VIOLET = (112, 78, 140)
GRAY = (106, 115, 123)
WHITE = (255, 255, 255)
PAIR_COUNT = 4
# Из reference-capture: z=1.1 м, roll=0, pitch=0.1 рад для всех 32 камер.
SURVEY_Z, SURVEY_PITCH = 1.1, 0.1


def xy(point):
    """Перевести план XY с Y вверх в изображение Rerun с Y вниз."""
    return point[0], -point[1]


def encoded(store, path):
    return rr.EncodedImage(contents=store.read(path),
                           media_type="image/jpeg" if path.endswith(".jpg") else "image/png")


def add_footprint(path):
    """Показать наблюдаемую RGB-D сетку, оставив неизвестные клетки пустыми."""
    with np.load(path) as data:
        scale = float(data["resolution_m"])
        origin = data["origin_xy_cell"]
        state = data["state"][::-1]
        colors = np.array([WHITE, (241, 243, 244), (169, 178, 186)], dtype=np.uint8)
        rr.log("plan/footprint/grid", rr.Transform3D(
            translation=[origin[0]*scale, -(origin[1]+len(state))*scale, 0],
            scale=[scale, scale, 1]),
            rr.Image(colors[state], draw_order=-5, magnification_filter="nearest"), static=True)



def view_plan(name, *paths):
    return bp.Spatial2DView(name=name, origin="/plan", background=WHITE,
                            contents=["+ /plan/footprint/**", "+ /plan/places/**", "+ /plan/scale/**",
                                      *paths],
                            visual_bounds=bp.VisualBounds2D(x_range=[-6.25, 6.25], y_range=[-3.0, 3.6]))


def blueprint(places, refs):
    galleries = [
        bp.Grid(*(bp.Spatial2DView(name=ref["id"], origin=f"/world/map/nodes/{place}/references/{ref['id']}/camera")
                  for ref in refs if ref["node"] == place), name=place, grid_columns=4)
        for place in places
    ]
    match_views = [bp.Spatial2DView(name=f"Rank {rank}", origin=f"/evidence/rank_{rank}", background=WHITE,
                                   contents=[f"+ /evidence/rank_{rank}/images",
                                             f"+ /evidence/rank_{rank}/inliers",
                                             f"+ /evidence/rank_{rank}/outliers"],
                                   visual_bounds=bp.VisualBounds2D(x_range=[0, 660], y_range=[0, 240]))
                   for rank in range(1, PAIR_COUNT + 1)]
    geometry_views = [
        bp.Spatial3DView(name=f"Rank {rank}", origin=f"/evidence/rank_{rank}/geometry", background=WHITE,
                         line_grid=False,
                         eye_controls=bp.EyeControls3D(position=[4, -5, -2.5], look_target=[0, 0, 2],
                                                       eye_up=[0, -1, 0]))
        for rank in range(1, PAIR_COUNT + 1)
    ]
    maps = bp.Tabs(
        view_plan("Metric plan", "+ /plan/physical/**", "+ /plan/inference/**"),
        view_plan("Ground truth", "+ /plan/physical/**", "+ /plan/inference/**", "+ /plan/evaluation/**"),
        view_plan("Visual similarity", "+ /plan/visual/**"),
        bp.Spatial3DView(name="Reference cameras", origin="/world", background=WHITE,
                         line_grid=False, contents=["+ /world/map/**", "+ /world/inference/**"],
                         eye_controls=bp.EyeControls3D(position=[0, -10, 11], look_target=[0, 0, 0], eye_up=[0, 0, 1])),
        bp.GraphView(name="Surface overlap", origin="/overlap", background=bp.archetypes.GraphBackground(color=WHITE)),
        name="Map layers",
    )
    return bp.Blueprint(
        bp.Tabs(
            bp.Vertical(
                bp.Horizontal(maps, bp.Spatial2DView(name="Query RGB", origin="/query/rgb", background=WHITE),
                              column_shares=[1.55, 1]),
                bp.Horizontal(
                    bp.Tabs(*match_views, name="XFeat matches"),
                    bp.TextDocumentView(name="Localization", origin="/query/decision"),
                    column_shares=[1.55, 1],
                ),
                row_shares=[1.18, 1],
                name="Replay",
            ),
            bp.Tabs(*geometry_views, name="Local 3D geometry"),
            bp.Tabs(*galleries, name="Reference images by place"),
            bp.Vertical(
                bp.TimeSeriesView(name="Filter weights", origin="/series/posterior",
                                  axis_y=bp.ScalarAxis(range=[0, 1], zoom_lock=True)),
                bp.TimeSeriesView(name="Cosine and acceptance threshold", origin="/series/retrieval"),
                bp.TimeSeriesView(name="CPU latency (ms)", origin="/series/latency"),
                name="History",
            ),
        ),
        bp.TimePanel(timeline="elapsed", state="collapsed", play_state="paused"),
        bp.BlueprintPanel(state="collapsed"),
        bp.SelectionPanel(expanded=False),
        auto_layout=False, auto_views=False,
    )


def log_camera(path, calibration, transform, *, static=False, scale=.28):
    """Связать позу, оптический фрустум и дочернее изображение в Rerun."""
    rr.log(path, rr.Transform3D(translation=transform[:3, 3], mat3x3=transform[:3, :3]), static=static)
    rr.log(path + "/camera",
           rr.Pinhole(image_from_camera=np.asarray(calibration["K"]).reshape(3, 3),
                      resolution=[calibration["width"], calibration["height"]],
                      camera_xyz=rr.ViewCoordinates.RDF, image_plane_distance=scale), static=static)


def log_static(store, bundle, calibration, footprint):
    locations = {n["id"]: (n["x"], n["y"]) for n in bundle["map"]["nodes"]}
    references = bundle["references"]
    rr.log("world", rr.ViewCoordinates.RFU, static=True)
    if footprint is not None:
        add_footprint(footprint)
    for node in bundle["map"]["nodes"]:
        name = node["id"]
        x, y = locations[name]
        lo_x, lo_y, hi_x, hi_y = node["bounds_xy"]
        corners = [(lo_x, lo_y), (hi_x, lo_y), (hi_x, hi_y), (lo_x, hi_y), (lo_x, lo_y)]
        rr.log(f"plan/places/{name}/bounds", rr.LineStrips2D([[xy(p) for p in corners]],
               colors=(127, 144, 158), radii=0.012), static=True)
        rr.log(f"plan/places/{name}", rr.Points2D([xy((x, y))], labels=[name], show_labels=True,
               colors=INK, radii=.085), static=True)
        rr.log(f"world/map/nodes/{name}/centre",
               rr.Points3D([(x, y, 0.03)], labels=[name], show_labels=True, colors=INK, radii=.085),
               static=True)
    for layer, edges, color in [("physical", bundle["map"]["edges"], BLUE),
                                ("visual", bundle["map"]["visual_pairs"], VIOLET)]:
        for edge in edges:
            a, b = edge["source"], edge["target"]
            # Визуальный слой показывает все попарные наблюдаемые максимумы cosine.
            label = f"{edge['score']:.2f}" if layer == "visual" else None
            rr.log(f"plan/{layer}/{a}–{b}",
                   rr.LineStrips2D([[xy(locations[a]), xy(locations[b])]], colors=color,
                                   radii=.025, labels=[label] if label else None, show_labels=bool(label)),
                   static=True)
            if layer == "physical":
                rr.log(f"world/map/edges/physical/{a}–{b}", rr.LineStrips3D(
                    [[(*locations[a], .04), (*locations[b], .04)]], radii=.03, colors=BLUE), static=True)
    for ref in references:
        path = f"world/map/nodes/{ref['node']}/references/{ref['id']}"
        pose = np.asarray(world_from_optical([ref["x"], ref["y"], SURVEY_Z, 0, SURVEY_PITCH, ref["yaw"]]))
        log_camera(path, calibration, pose, static=True)
        rr.log(path + "/camera", encoded(store, ref["rgb"]), static=True)
    overlap = bundle["map"]["overlap"]
    # Схема по углам съёмки для совместно расположенных эталонов.
    points = [[locations[r["node"]][0] + .55 * np.cos(r["yaw"]),
               -locations[r["node"]][1] - .55 * np.sin(r["yaw"])] for r in references]
    selected = set(overlap["selected"])
    rr.log("overlap", rr.GraphNodes(node_ids=[r["id"] for r in references], positions=points,
           labels=[r["id"].removeprefix("reference_") for r in references],
           colors=[VIOLET if r["id"] in selected else GRAY for r in references],
           radii=.07, show_labels=True),
           rr.GraphEdges([(e["source"], e["target"]) for e in overlap["edges"]]), static=True)
    rr.log("plan/scale/1_m", rr.LineStrips2D([[(-5.4, 2.5), (-4.4, 2.5)]],
           colors=INK, radii=.032, labels=["1 m"], show_labels=True), static=True)
    return locations


def matching_view(store, frame, candidate):
    """Составить растровый фон. Координаты линий логируются отдельно от фото."""
    mosaic = Image.new("RGB", (660, 240), WHITE)
    transforms = []
    for path, x in [(frame["rgb"], 0), (candidate["rgb"], 340)]:
        with Image.open(io.BytesIO(store.read(path))) as image:
            left, top = x, 0
            resized = image.convert("RGB")
            resized.thumbnail((320, 240))
            left += (320-resized.width) // 2
            top += (240-resized.height) // 2
            mosaic.paste(resized, (left, top))
            transforms.append((np.array([left, top]), np.array(resized.size) / np.array(image.size)))
    buf = io.BytesIO()
    mosaic.save(buf, "JPEG", quality=83)
    return rr.EncodedImage(contents=buf.getvalue(), media_type="image/jpeg", draw_order=-1), transforms


def log_pair(store, frame, candidate, pair, rank, camera):
    prefix = f"evidence/rank_{rank}"
    image, transforms = matching_view(store, frame, candidate)
    rr.log(prefix + "/images", image)
    (q_origin, q_scale), (r_origin, r_scale) = transforms
    matches = {True: [], False: []}
    for match in pair["matches"]:
        matches[bool(match["inlier"])].append([
            q_origin + np.asarray(match["q"]) * q_scale, r_origin + np.asarray(match["r"]) * r_scale,
        ])
    for flag, name, color in [(True, "inliers", (*GREEN, 250)), (False, "outliers", (*ORANGE, 135))]:
        entity = prefix + "/" + name
        rr.log(entity, rr.LineStrips2D(matches[flag], colors=color, radii=.65 if flag else .4, draw_order=1)
               if matches[flag] else rr.Clear(recursive=False))
    geometry = prefix + "/geometry"
    rr.log(geometry, rr.ViewCoordinates.RDF, static=True)
    points = pair["points_xyz_m"]
    rr.log(geometry + "/reference_points", rr.Points3D(points, colors=BLUE, radii=.023)
           if points else rr.Clear(recursive=False))
    pose = pair["T_query_reference"]
    if pose is None:
        rr.log(geometry + "/query", rr.Clear(recursive=True))
    else:
        log_camera(geometry + "/query", camera, np.linalg.inv(np.asarray(pose)))


def log_series_schema(locations, threshold):
    for (name, _), color in zip(locations.items(), [BLUE, GREEN, VIOLET, ORANGE], strict=True):
        rr.log(f"series/posterior/{name}", rr.SeriesLines(names=name, colors=color), static=True)
    rr.log("series/retrieval/top_1", rr.SeriesLines(names="Top-1 cosine", colors=BLUE), static=True)
    rr.log("series/retrieval/threshold", rr.SeriesLines(names=f"Threshold {threshold:.3f}", colors=GRAY), static=True)
    rr.log("series/latency/retrieval_and_filter", rr.SeriesLines(names="Retrieval + filter", colors=BLUE), static=True)
    rr.log("series/latency/geometry", rr.SeriesLines(names="XFeat + PnP (four pairs)", colors=ORANGE), static=True)


def log_frame(store, frame, diag, truth, index, locations, threshold, camera, truth_path, path_segments):
    rr.set_time("frame", sequence=index)
    rr.set_time("elapsed", duration=frame["t"])
    rr.log("query/rgb", encoded(store, frame["rgb"]))
    state = frame["tracker"]["node"]
    if state in locations:
        pos = locations[state]
        rr.log("plan/inference/state", rr.Points2D([xy(pos)], colors=GREEN, radii=.15))
        rr.log("world/inference/state", rr.Points3D([(*pos, .05)], colors=GREEN, radii=.13))
        if not path_segments[-1] or path_segments[-1][-1] != xy(pos):
            path_segments[-1].append(xy(pos))
        steps = [segment for segment in path_segments if len(segment) > 1]
        if steps:
            rr.log("plan/inference/filter_history", rr.LineStrips2D(steps, colors=(*GREEN, 140), radii=.025))
    else:
        rr.log("plan/inference/state", rr.Clear(recursive=False))
        rr.log("world/inference/state", rr.Clear(recursive=False))
        if path_segments[-1]:
            path_segments.append([])
    route = [xy(locations[name]) for name in frame["route"]]
    rr.log("plan/inference/route", rr.LineStrips2D([route], colors=GREEN, radii=.045)
           if len(route) > 1 else rr.Clear(recursive=False))
    if truth is not None:
        p = xy((truth["x"], truth["y"]))
        truth_path.append(p)
        rr.log("plan/evaluation/position", rr.Points2D([p], colors=ORANGE, radii=.09))
        if len(truth_path) > 1:
            rr.log("plan/evaluation/trajectory", rr.LineStrips2D([truth_path], colors=ORANGE, radii=.02))
    for node, score in frame["tracker"]["posterior"].items():
        rr.log(f"series/posterior/{node}", rr.Scalars(score))
    rr.log("series/retrieval/top_1", rr.Scalars(frame["candidates"][0]["score"]))
    rr.log("series/retrieval/threshold", rr.Scalars(threshold))
    rr.log("series/latency/retrieval_and_filter", rr.Scalars(frame["latency_ms"]))
    rr.log("series/latency/geometry", rr.Scalars(diag["latency_ms"]))
    pairs = {p["reference_id"]: p for p in diag["pairs"]}
    lines = ["| Rank | Place | Cosine | PnP inliers / pairs |", "|---:|:---|---:|---:|"]
    for rank, candidate in enumerate(frame["candidates"], 1):
        pair = pairs[candidate["reference_id"]]
        lines.append(f"| {rank} | {candidate['node']} | {candidate['score']:.3f} | "
                     f"{pair['inliers']} / {len(pair['matches'])} |")
        log_pair(store, frame, candidate, pair, rank, camera)
    route_text = " → ".join(frame["route"]) or "—"
    text = [f"**Frame {index:03d} · {frame['t']:.2f} s**",
            f"Independent **{frame['independent']['node']}** · filter **{state}**",
            f"Route {route_text}", *lines, "Match plates: query left · reference right.",
            "Teal = PnP inlier · orange = other match."]
    rr.log("query/decision", rr.TextDocument("\n\n".join(text[:3]) + "\n\n" +
           "\n".join(lines) + "\n\n" + "\n\n".join(text[-2:]), media_type=rr.MediaType.MARKDOWN))


def write_replay(store, output, footprint):
    bundle = json.loads(store.read("bundle.json"))
    diagnostics = json.loads(store.read("diagnostics.json"))
    truth = {r["id"]: r for r in bundle["evaluation"]["frames"]}
    threshold = bundle["summary"]["rejection_threshold"]
    rr.init("visual-localization.small-house", strict=True)
    rr.save(output, default_blueprint=blueprint([n["id"] for n in bundle["map"]["nodes"]], bundle["references"]))
    locations = log_static(store, bundle, diagnostics["reference_calibration"], footprint)
    log_series_schema(locations, threshold)
    truth_path, path_segments = [], [[]]
    for index, frame in enumerate(bundle["frames"]):
        log_frame(store, frame, diagnostics["frames"][frame["id"]], truth.get(frame["id"]), index,
                  locations, threshold, diagnostics["query_calibration"], truth_path, path_segments)
    rr.get_data_recording().flush()
    return len(bundle["frames"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DEMO)
    parser.add_argument("--footprint", type=Path, default=ROOT / "docs/lab_evidence/rerun/small-house-footprint.npz")
    parser.add_argument("--output", type=Path, default=ROOT / ".lab/rerun/small-house.rrd")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frames = write_replay(Bundle(args.bundle), args.output, args.footprint)
    print(f"{args.output} · {frames} frames")


if __name__ == "__main__":
    main()
