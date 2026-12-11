#!/usr/bin/env python3
"""Записать карту состава эталонов в существующий Rerun."""
import argparse
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as bp

from lab_litevloc import read
from lab_localization_coverage import LAB, OUT, SURVEY, survey, valid_edges
from lab_rerun import INK, BLUE, GREEN, ORANGE, WHITE, add_footprint, log_camera, xy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", default="fixed-topk-cover")
    parser.add_argument("--budget", type=int, default=4)
    parser.add_argument("--out", type=Path, default=OUT / "map.rrd")
    args = parser.parse_args()
    chosen = read(OUT / "selection.json")["budgets"][str(args.budget)][args.method]
    results = read(OUT / "results.json")
    metrics = results["eval"]["methods"][str(args.budget)][args.method]["overall"]
    rows, poses, _ = survey()
    topology = read(LAB / "datasets/house-sequences-v1/physical-navigation.json")
    locations = {row["id"]: row["center_xy"] for row in topology["nodes"]}
    calibration = read(SURVEY / "camera.json")

    plan = bp.Spatial2DView(name="Small House · plan (m)", origin="/plan", background=WHITE,
                           visual_bounds=bp.VisualBounds2D(x_range=[-5.8, 5.3], y_range=[-2.0, 3.4]))
    cameras = bp.Spatial3DView(name="Keyframe cameras", origin="/world", background=WHITE,
                              line_grid=False, eye_controls=bp.EyeControls3D(
                                  position=[0, -8, 10], look_target=[0, 0, .4], eye_up=[0, 0, 1]))
    matrix = bp.Spatial2DView(name="Development pairs", origin="/coverage",
                             background=WHITE)
    info = bp.Vertical(bp.TextDocumentView(name="Map composition", origin="/study"),
                       bp.Spatial2DView(name="Selected reference RGB", origin="/inspection/rgb",
                                        background=WHITE), row_shares=[1, 1])
    rr.init("uirs_reference_coverage", spawn=False)
    rr.save(args.out, default_blueprint=bp.Blueprint(
        bp.Tabs(bp.Horizontal(plan, info, column_shares=[2.4, 1], name="Map"), cameras, matrix),
        bp.BlueprintPanel(expanded=False), bp.TimePanel(timeline="reference", expanded=False),
        auto_layout=False, auto_views=False))
    add_footprint(LAB / "revision/house-map/free_space2d.npz")
    rr.log("world", rr.ViewCoordinates.RFU, static=True)
    rr.log("plan/physical/recorded_transitions", rr.LineStrips2D(
        [[xy(locations[e["source"]]), xy(locations[e["target"]])] for e in topology["edges"]],
        colors=(112, 121, 129), radii=.018, draw_order=1), static=True)
    rr.log("plan/physical/places", rr.Points2D(
        [xy(value) for value in locations.values()], colors=INK, radii=.075, draw_order=3), static=True)
    rr.log("plan/scale/1_m", rr.LineStrips2D([[(-5.4, 2.8), (-4.4, 2.8)]],
           colors=INK, radii=.019, labels=["1 m"], show_labels=True), static=True)
    floor = np.array([xy(p[:2, 3]) for p in poses])
    axis = poses[:, :2, 2] * [1, -1]
    rr.log("plan/cameras/candidate_headings", rr.Arrows2D(origins=floor, vectors=axis * .45,
           colors=(169, 178, 186), radii=.013, draw_order=2), static=True)
    rr.log("plan/cameras/selected_headings", rr.Arrows2D(origins=floor[chosen], vectors=axis[chosen] * .64,
           colors=BLUE, radii=.025, draw_order=4), static=True)
    rr.log("plan/physical/place_names", rr.Points2D(
        [[x, -y - .85] for x, y in locations.values()], labels=list(locations), show_labels=True,
        colors=INK, radii=.001, draw_order=5), static=True)
    counts = [sum(i // 8 == site for i in chosen) for site in range(len(locations))]
    count_rows = "\n".join(f"- {place}: {count} camera(s)" for place, count in zip(locations, counts, strict=True))
    title = {"fixed-topk-cover": "Maximum Coverage · Top-3",
             "retrieval-greedy": "Greedy retrieval",
             "geometry-cover": "Maximum Coverage · geometry"}.get(args.method, args.method)
    rr.log("study", rr.TextDocument(
        f"## {title}\n"
        f"**{metrics['correct']}/{metrics['n']}** correct on the independent pass. "
        f"{metrics['wrong']} false accepts, {metrics['reject']} rejects.\n\n"
        f"{args.budget} cameras at {sum(count > 0 for count in counts)} places. "
        "Blue arrows mark the selection.\n"
        f"{count_rows}\n\n"
        "Scrub the reference timeline for RGB. Matrix rows are cameras in survey order. "
        "Green denotes correct poses, orange false accepts.",
        media_type="text/markdown"), static=True)
    with np.load(OUT / "dev.npz") as data:
        accepted, correct = valid_edges(data)
    colors = np.array([WHITE, ORANGE, GREEN], dtype=np.uint8)
    states = np.where(correct, 2, accepted.astype(int))
    rr.log("coverage/pair_outcomes", rr.Image(colors[states.T], magnification_filter="nearest"), static=True)
    for timeline, index in enumerate(sorted(chosen), start=1):
        site = list(locations)[index // 8]
        path = f"world/map/{site}/{rows[index]['id']}"
        log_camera(path, calibration, poses[index], static=True, scale=.33)
        rr.log(path + "/camera", rr.EncodedImage(path=rows[index]["rgb"]), static=True)
        rr.set_time("reference", sequence=timeline)
        rr.log("inspection/rgb", rr.EncodedImage(path=rows[index]["rgb"]))
        rr.log("plan/cameras/active_heading", rr.Arrows2D(origins=[floor[index]], vectors=[axis[index] * .78],
               colors=ORANGE, radii=.032, draw_order=6, labels=[f"{site} · {index:02d}"], show_labels=True))
    rr.get_data_recording().flush()
    print(args.out)


if __name__ == "__main__":
    main()
