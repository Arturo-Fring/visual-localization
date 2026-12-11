#!/usr/bin/env python3
"""Записать пространственное обследование и локализацию в одном RRD."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import rerun as rr
import rerun.blueprint as bp

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".lab/bookstore-drive"
BLUE = (29, 94, 148)
CYAN = (29, 137, 161)
GREEN = (22, 126, 91)
ORANGE = (208, 98, 36)
GRAY = (151, 160, 170)
INK = (41, 52, 62)
WHITE = (255, 255, 255)
GRAPH_AXES = (70, -70)


def read(path):
    return json.loads(path.read_text())


def rgb(path):
    # Viewer 0.32.2 может зациклиться в VideoStreamCache на переменных временных рядах EncodedImage.
    with Image.open(path) as image:
        return rr.Image(np.asarray(image.convert("RGB")))


def camera(path, pose, intr, *, size=.23, color=BLUE, static=False):
    rr.log(path, rr.Transform3D(translation=pose[:3, 3], mat3x3=pose[:3, :3]), static=static)
    rr.log(path + "/rgb", rr.Pinhole(image_from_camera=intr["k"], resolution=intr["shape"],
                                     camera_xyz=rr.ViewCoordinates.RDF, image_plane_distance=size,
                                     color=color, line_width=rr.Radius.ui_points(1.)), static=static)


def observed_cloud(survey, poses):
    """Спроецировать измеренную глубину в карту и убрать повторные воксели."""
    width, height = survey["shape"]
    y, x = np.mgrid[0:height:5, 0:width:5]
    rays = np.column_stack((x.ravel(), y.ravel(), np.ones(x.size))) @ np.linalg.inv(survey["k"]).T
    cells, colors = [], []
    for stamp, pose in zip(survey["stamps"][::2], poses[::2], strict=True):
        folder = OUT / "survey"
        depth = np.load(folder / f"{stamp}.npy")[y, x].ravel()
        mask = (depth > .27) & (depth < 6)
        xyz = (rays[mask] * depth[mask, None]) @ pose[:3, :3].T + pose[:3, 3]
        vertical = (xyz[:, 2] > -.04) & (xyz[:, 2] < 2.4)
        cells.append(xyz[vertical])
        img = np.asarray(Image.open(folder / f"{stamp}.png").convert("RGB"))
        colors.append(img[y, x].reshape(-1, 3)[mask][vertical])
    points, rgb = np.concatenate(cells), np.concatenate(colors)
    _, keep = np.unique(np.floor(points / .035).astype(np.int32), axis=0, return_index=True)
    rr.log("world/observed", rr.Points3D(points[keep], colors=rgb[keep], radii=.018), static=True)
    return int(len(keep))


def gazebo_assets(poses):
    """Показать исходные collision и visual меши в отдельном диагностическом виде."""
    sys.path.insert(0, str(ROOT))
    from uirs.geometry.camera_frames import world_from_optical
    from uirs.maps.collision_control import instances_from_expanded_sdf

    cache = ROOT / ".lab/cache"
    sdf = cache / "bookstore-expanded.sdf"
    if not sdf.exists():
        return 0, 0
    instances = instances_from_expanded_sdf(sdf, ROOT / ".lab/sources/worlds/aws-bookstore")
    true = np.load(OUT / "survey/evaluation-only-poses.npy")
    align = poses[0] @ np.linalg.inv(true[0])
    optical_from_link = np.asarray(world_from_optical([0.] * 6)).T
    from_y_up = np.array([[1., 0, 0], [0, 0, -1.], [0, 1., 0]])
    loaded = {}
    count = 0
    textured = set()
    for instance in instances:
        asset = cache / "collision-ply" / (instance.mesh_path.parent.parent.name + ".ply")
        if not asset.exists():
            continue
        if asset not in loaded:
            with asset.open("rb") as stream:
                info = {}
                for line in iter(stream.readline, b"end_header\n"):
                    if not line:
                        raise ValueError(f"Truncated PLY {asset}")
                    if line.startswith(b"element "):
                        _, kind, num = line.split()
                        info[kind] = int(num)
                xyz = np.frombuffer(stream.read(info[b"vertex"] * 12), dtype="<f4").reshape(-1, 3)
                dtype = np.dtype([("n", "u1"), ("idx", "<u4", 3)])
                faces = np.frombuffer(stream.read(info[b"face"] * dtype.itemsize), dtype=dtype)
                if (faces["n"] != 3).any():
                    raise ValueError(f"Nontriangular PLY {asset}")
                loaded[asset] = xyz, faces["idx"]
        xyz, tris = loaded[asset]
        t = align @ np.asarray(world_from_optical(instance.xyz_rpy)) @ optical_from_link
        points = (xyz * instance.scale_xyz) @ t[:3, :3].T + t[:3, 3]
        rr.log(f"world/gazebo/{instance.name}", rr.Mesh3D(vertex_positions=points,
               triangle_indices=tris, albedo_factor=(187, 195, 205, 255)), static=True)
        count += 1
        model = instance.mesh_path.parent.parent.name
        visual = cache / "bookstore-visual" / (model + ".glb")
        # По одному visual-экземпляру типа. Остальные доступны как collision.
        if visual.is_file() and model not in textured:
            path = f"world/gazebo_visual/{instance.name}"
            rr.log(path, rr.Transform3D(translation=t[:3, 3],
                                        mat3x3=t[:3, :3] @ np.diag(instance.scale_xyz) @ from_y_up),
                   rr.Asset3D(path=visual), static=True)
            textured.add(model)
    return count, len(textured)


def matching(frame, current, key):
    """Связать RGB и линии репроекции в двухмерной панели."""
    a = Image.open(OUT / "map" / f"seq/{key:06d}.color.jpg").convert("RGB")
    b = Image.open(current).convert("RGB")
    mosaic = Image.new("RGB", (a.width + b.width, a.height))
    mosaic.paste(a, (0, 0))
    mosaic.paste(b, (a.width, 0))
    rr.log("inspection/matching", rr.Image(np.asarray(mosaic), draw_order=0))
    p = frame["pairs"]
    q0, q1 = np.asarray(p["a"]).reshape(-1, 2), np.asarray(p["b"]).reshape(-1, 2)
    mask = np.array(p["inlier"], dtype=bool)
    lines = np.stack((q0, q1 + [a.width, 0]), axis=1)
    for name, color, rows, order in (("outside_3px", (191, 83, 33, 100), lines[~mask], 1),
                                     ("within_3px", (16, 136, 108, 200), lines[mask], 2)):
        rr.log(f"inspection/matching/{name}", rr.LineStrips2D(rows, colors=color, radii=.45, draw_order=order))


def canvas(name, origin):
    return bp.Spatial2DView(name=name, origin=origin, background=WHITE)


def blueprint(active_tab=0, graph_positions=None):
    eye = bp.EyeControls3D(position=[8, -7, 15], look_target=[3, 1, .2], eye_up=[0, 0, 1])

    def space(name, *contents):
        return bp.Spatial3DView(name=name, origin="/world", contents=list(contents),
                                background=WHITE, line_grid=False, eye_controls=eye)

    def graph_view(name, layer):
        bounds = None
        if graph_positions is not None:
            xy = graph_positions[:, :2] * GRAPH_AXES
            pad = .12 * np.ptp(xy, axis=0).max()
            x, y = zip(xy.min(axis=0) - pad, xy.max(axis=0) + pad, strict=True)
            bounds = bp.VisualBounds2D(x_range=x, y_range=y)
        return bp.GraphView(name=name, origin=f"/graphs/{layer}", visual_bounds=bounds,
                            background=bp.archetypes.GraphBackground(color=WHITE))

    observed = "+ /world/observed"
    survey = "+ /world/survey/**"
    refer = "+ /world/keyframes/selected/**"
    localization = bp.Vertical(
        bp.Horizontal(space("Bookstore · observed geometry", observed, survey, refer,
                            "+ /world/localization/**"),
                      bp.Vertical(canvas("Current RGB", "/inspection/current"),
                                  canvas("Reference / query matches", "/inspection/matching")),
                      column_shares=[1.8, 1]),
        bp.Horizontal(
            *(canvas(f"Candidate {i + 1}", f"/inspection/candidates/{i + 1}") for i in range(3)),
            bp.TimeSeriesView(name="Inliers", origin="/diagnostics/online"),
        ), row_shares=[3.4, 1], name="Localization")
    static = bp.Horizontal(
        space("Survey and reference cameras", observed, survey, "+ /world/keyframes/**"),
        bp.Vertical(canvas("Survey RGB · survey_s", "/inspection/survey"),
                    graph_view("Verified covisibility", "covis")),
        column_shares=[1.8, 1], name="Map")
    diagnostic = bp.Horizontal(
        space("Evaluation trajectories", observed, "+ /world/localization/**",
              "+ /world/evaluation/**"),
        bp.Vertical(bp.TimeSeriesView(name="Position error · m", origin="/diagnostics/eval"),
                    graph_view("Recorded traversals", "physical")),
        column_shares=[1.8, 1], name="Evaluation")
    gazebo = bp.Tabs(
        space("Collision", "+ /world/gazebo/**", "+ /world/evaluation/**", "+ /world/localization/**"),
        space("Original textures", "+ /world/gazebo_visual/**", "+ /world/evaluation/**"),
        name="Gazebo diagnostic",
    )
    timeline = "survey_s" if active_tab == 1 else "localization_s"
    return bp.Blueprint(bp.Tabs(localization, static, diagnostic, gazebo, active_tab=active_tab),
                        bp.TimePanel(timeline=timeline, expanded=False),
                        bp.BlueprintPanel(expanded=False), bp.SelectionPanel(expanded=False),
                        auto_layout=False, auto_views=False)


def graph(layer, positions, color, selected):
    basename = {"physical": "trav", "covis": "covis"}[layer]
    edges = [line.split() for line in (OUT / f"map/edges_{basename}.txt").read_text().splitlines()]
    names = [str(i) for i in range(len(positions))]
    # GraphView uses diagram units, while the keyframes are in metres.
    xy = positions[:, :2] * GRAPH_AXES
    rr.log(f"graphs/{layer}", rr.GraphNodes(names, positions=xy,
           colors=[color if i in selected else GRAY for i in range(len(names))],
           show_labels=False, radii=[4. if i in selected else 2.5 for i in range(len(names))]),
           rr.GraphEdges([(a, b) for a, b, _ in edges], graph_type="undirected"), static=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "bookstore.rrd")
    parser.add_argument("--start-tab", choices=("localization", "map", "evaluation", "gazebo"), default="localization")
    args = parser.parse_args()
    survey = dict(np.load(OUT / "survey/inputs.npz"))
    evaluation = dict(np.load(OUT / "eval/inputs.npz"))
    p = dict(np.load(OUT / "map-poses.npz"))
    prediction = read(OUT / "localization.json")
    truth = np.load(OUT / "eval/diagnostic-world-aligned.npy")
    survey_truth = np.load(OUT / "survey/evaluation-only-poses.npy")
    native_path = OUT / "native-litevloc-rgbd.json"
    native = read(native_path)["records"] if native_path.exists() else None
    rgb_path = OUT / "native-litevloc-rgb.json"
    native_rgb = read(rgb_path)["records"] if rgb_path.exists() else None
    selection = set(read(OUT / "selection.json")["maps"]["max-top3"])
    poses = p["poses"][p["keyframes"]]

    rr.init("bookstore_mapping_and_localization", spawn=False)
    first_tab = ("localization", "map", "evaluation", "gazebo").index(args.start_tab)
    rr.save(args.out, default_blueprint=blueprint(first_tab, poses[:, :3, 3]))
    rr.log("world", rr.ViewCoordinates.RFU, static=True)
    count = observed_cloud(survey, p["poses"])
    # Истинная траектория привязана по первой позе только в диагностическом слое.
    align = p["poses"][0] @ np.linalg.inv(survey_truth[0])
    rr.log("world/evaluation/survey_truth", rr.LineStrips3D([(align @ survey_truth)[:, :3, 3]],
           colors=(150, 104, 170), radii=.018), static=True)
    rr.log("world/evaluation/query_truth", rr.LineStrips3D([truth[:, :3, 3]], colors=GRAY, radii=.025), static=True)
    rr.log("world/survey/estimated_path", rr.LineStrips3D([p["poses"][:, :3, 3]], colors=BLUE,
           radii=rr.Radius.ui_points(1.5)), static=True)
    num_meshes, textured = gazebo_assets(p["poses"])
    for layer, color in (("physical", BLUE), ("covis", CYAN)):
        graph(layer, poses[:, :3, 3], color, selection)
    for i, index in enumerate(p["keyframes"]):
        stamp = survey["stamps"][index]
        path = f"world/keyframes/{'selected' if i in selection else 'pool'}/kf_{i:03d}"
        camera(path, poses[i], survey, size=.115 if i in selection else .075,
               color=CYAN if i in selection else GRAY, static=True)
        rr.log(path + "/rgb", rgb(OUT / "map" / f"seq/{i:06d}.color.jpg"), static=True)
        rr.log(path, rr.Points3D([[0, 0, 0]], colors=CYAN if i in selection else GRAY, radii=.026),
               rr.AnyValues(keyframe=i, survey_s=float(stamp - survey["stamps"][0]) * 1e-9,
                            survey_frame=int(index),
                            candidate_map=i in selection), static=True)
    for rank, color in enumerate((BLUE, CYAN, GRAY), start=1):
        rr.log(f"diagnostics/online/rank_{rank}_inliers", rr.SeriesLines(names=f"PnP {rank}", colors=color), static=True)
    if native_rgb is not None:
        rr.log("diagnostics/online/litevloc_rgb_verification",
               rr.SeriesLines(names="LiteVLoc RGB", colors=ORANGE), static=True)
    keyframe_ids = {index: i for i, index in enumerate(p["keyframes"])}
    for index, stamp in enumerate(survey["stamps"]):
        rr.set_time("survey_s", duration=float(stamp - survey["stamps"][0]) * 1e-9)
        rr.log("inspection/survey", rgb(OUT / "survey" / f"{stamp}.png"),
               rr.AnyValues(keyframe=int(keyframe_ids.get(index, -1))))
        camera("world/survey/current", p["poses"][index], survey, size=.16)
    rr.disable_timeline("survey_s")
    line = []
    for index, frame in enumerate(prediction):
        stamp = frame["stamp"]
        rr.set_time("localization_s", duration=(stamp - prediction[0]["stamp"]) * 1e-9)
        current = OUT / "eval" / f"{stamp}.png"
        rr.log("inspection/current", rgb(current))
        for rank, candidate in enumerate(frame["candidates"], start=1):
            reference = OUT / "map" / f"seq/{candidate['id']:06d}.color.jpg"
            rr.log(f"inspection/candidates/{rank}", rgb(reference), rr.AnyValues(
                keyframe=candidate["id"], cosine=candidate["cosine"], pnp_inliers=candidate["inliers"]))
            rr.log(f"diagnostics/online/rank_{rank}_inliers", rr.Scalars(candidate["inliers"]))
        matching(frame, current, frame["diagnostic_id"])
        if frame["pose"] is not None:
            pose = np.asarray(frame["pose"])
            tone = GREEN
            camera("world/localization/current", pose, evaluation, size=.24, color=GREEN)
            rr.log("world/localization/current/rgb", rgb(current))
            if line:
                rr.log(f"world/localization/accepted_trajectory/segment_{index:03d}",
                       rr.LineStrips3D([[line[-1], pose[:3, 3]]], colors=tone, radii=.022))
            line.append(pose[:3, 3])
            rr.log("diagnostics/eval/position_m", rr.Scalars(frame["error"][0]))
        else:
            rr.log("world/localization/current", rr.Clear(recursive=True))
            line.clear()
        if native is not None and native[index]["localized"]:
            center = native[index]["est_trans"]
            rr.log(f"world/evaluation/litevloc/pose_{index:03d}", rr.Points3D([center], colors=ORANGE, radii=.05))
            rr.log("diagnostics/eval/litevloc_position_m", rr.Scalars(float(np.linalg.norm(center - truth[index, :3, 3]))))
        if native_rgb is not None:
            row = native_rgb[index]
            verified = row.get("verified_global_node")
            rr.log("diagnostics/online/litevloc_rgb_verification", rr.Scalars(row["vpr_max_inliers"] or 0),
                   rr.AnyValues(verified_map_id=sorted(selection)[verified] if verified is not None else -1))
        rr.log("world/evaluation/query_camera", rr.Points3D([truth[index, :3, 3]], colors=GRAY, radii=.052))
    rr.get_data_recording().flush()
    print(args.out, count, "observed points;", num_meshes, "Gazebo collision meshes;", textured, "textured assets")


if __name__ == "__main__":
    main()
