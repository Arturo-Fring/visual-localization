#!/usr/bin/env python3
"""EXP-022: inspect an exploratory AWS house recording for OFFLINE map authoring.

Uses Gazebo GT only to build a draft map / frame-location diagnostics, NEVER
for inference or tuning on an independent query/test. Does not assign node IDs.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
from pathlib import Path
import statistics
import xml.etree.ElementTree as ET


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def nearest_gt(gt: list[dict], stamps: list[float], t: float,
               tolerance_s: float = .25) -> tuple[dict, float] | None:
    j = bisect.bisect_left(stamps, t)
    options = [gt[k] for k in (j-1, j) if 0 <= k < len(gt)]
    if not options:
        return None
    selected = min(options, key=lambda row: abs(float(row["stamp"])-t))
    dt = abs(float(selected["stamp"])-t)
    return (selected, dt) if dt <= tolerance_s else None


def choose_frames(aligned: list[dict], count: int) -> list[dict]:
    """Chronological representative thumbnails across recorded time."""
    if count < 1:
        raise ValueError("samples must be positive")
    if len(aligned) <= count:
        return aligned[:]
    indexes = sorted({round(i * (len(aligned)-1) / (count-1))
                     for i in range(count)}) if count > 1 else [len(aligned)//2]
    return [aligned[i] for i in indexes]


def landmarks_from_world(path: Path) -> list[dict]:
    """Markers are the world SDF's nominal *model origins*, NOT collision bounds."""
    root = ET.parse(path).getroot()
    points = []
    for model in root.findall("./world/model"):
        pose = model.findtext("pose")
        if not pose:
            continue
        values = [float(x) for x in pose.split()]
        if len(values) != 6:
            continue
        name = model.get("name", "unnamed")
        if not all(math.isfinite(x) for x in values[:2]):
            continue
        points.append({"name": name, "x": values[0], "y": values[1]})
    if not points:
        raise ValueError("No SDF model origins available: " + str(path))
    return points


def collect_survey(session: Path) -> tuple[dict, list[dict], list[dict]]:
    frames = read_csv(session / "derived/frames.csv")
    gt = read_csv(session / "evaluation/ground_truth.csv")
    if not frames or not gt:
        raise ValueError("Survey requires exported frames.csv and ground_truth.csv")
    gt.sort(key=lambda row: float(row["stamp"]))
    stamps = [float(row["stamp"]) for row in gt]
    if any(not math.isfinite(t) for t in stamps):
        raise ValueError("Non-finite GT timestamps")
    aligned = []
    for index, frame in enumerate(frames):
        t = float(frame["stamp"])
        match = nearest_gt(gt, stamps, t)
        if match is None:
            continue
        pose, dt = match
        path = session / frame["image_path"]
        if not path.is_file():
            raise FileNotFoundError("Missing exported camera image: " + str(path))
        aligned.append({
            "index": index, "stamp": t,
            "elapsed_s": round(t - float(frames[0]["stamp"]), 3),
            "x": float(pose["x"]), "y": float(pose["y"]),
            "yaw_deg": round(math.degrees(float(pose["yaw"])), 1),
            "gt_time_offset_s": round(dt, 5),
            "image_path": frame["image_path"]
        })
    if not aligned:
        raise ValueError("No camera frames aligned with GT (<0.25 s). Check timestamps")
    xy = [(float(row["x"]), float(row["y"])) for row in gt]
    path_m = sum(math.hypot(b[0]-a[0], b[1]-a[1])
                 for a, b in zip(xy, xy[1:]))
    report = {
        "experiment": "EXP-022 survey (map-authoring only)",
        "session": session.name,
        "camera_frames": len(frames),
        "camera_frames_aligned_with_GT": len(aligned),
        "camera_frames_without_GT": len(frames)-len(aligned),
        "GT_samples": len(gt),
        "survey_duration_sim_s": round(stamps[-1]-stamps[0], 2),
        "path_length_GT_m": round(path_m, 3),
        "start_xy_m": [round(x, 3) for x in xy[0]],
        "end_xy_m": [round(x, 3) for x in xy[-1]],
        "GT_x_range_m": [round(min(x for x,_ in xy), 3),
                         round(max(x for x,_ in xy), 3)],
        "GT_y_range_m": [round(min(y for _,y in xy), 3),
                         round(max(y for _,y in xy), 3)],
        "median_camera_GT_offset_s": round(statistics.median(
            row["gt_time_offset_s"] for row in aligned), 4),
        "note": "GT is used ONLY for exploratory map authoring. No room nodes are "
                "automatically inferred, and this recording is not an independent test.",
    }
    return report, aligned, gt


def plot_trajectory(gt: list[dict], landmarks: list[dict],
                    samples: list[dict], destination: Path,
                    zoom: bool = False) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = [float(row["x"]) for row in gt]
    y = [float(row["y"]) for row in gt]
    fig, ax = plt.subplots(figsize=(11, 7.4))
    if not zoom:
        for landmark in landmarks:
            ax.plot(landmark["x"], landmark["y"], ".", color="0.80", markersize=3)
        highlight = ("sofa", "bed_", "wardrobe", "kitchentable", "kitchencabinet",
                     "refrigerator", "tv_", "readingdesk", "coffeetable",
                     "door_01", "roomwall")
        for point in landmarks:
            if any(word in point["name"].lower() for word in highlight):
                ax.annotate(point["name"].split("_01")[0], (point["x"],point["y"]),
                            fontsize=6, alpha=.55, xytext=(3,2),
                            textcoords="offset points")
    ax.plot(x, y, linewidth=2.2, label="Survey GT (map authoring only)")
    ax.scatter([x[0]], [y[0]], marker="o", s=60, label="start")
    ax.scatter([x[-1]], [y[-1]], marker="x", s=80, label="end")
    for number, sample in enumerate(samples, 1):
        ax.plot(sample["x"], sample["y"], "o", markersize=3)
        ax.annotate(str(number), (sample["x"],sample["y"]),
                    xytext=(5,5), textcoords="offset points",
                    fontsize=8)
    if zoom:
        pad=max(1.0,.15*max(max(x)-min(x),max(y)-min(y)))
        ax.set_xlim(min(x)-pad,max(x)+pad)
        ax.set_ylim(min(y)-pad,max(y)+pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set(xlabel="Gazebo world X [m]", ylabel="Gazebo world Y [m]",
           title="EXP-022 | " + ("survey path (zoom)" if zoom
                                else "house origins + survey route"))
    ax.grid(alpha=.2)
    ax.legend(loc="best",fontsize=8)
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def make_contact_sheet(session: Path, samples: list[dict],
                       destination: Path) -> None:
    from PIL import Image, ImageDraw, ImageOps
    columns=4
    thumb_w, thumb_h=320, 240
    header_h=53
    rows=math.ceil(len(samples)/columns)
    sheet=Image.new("RGB", (columns*thumb_w, rows*(thumb_h+header_h)), "white")
    draw=ImageDraw.Draw(sheet)
    for number, entry in enumerate(samples, 1):
        col=(number-1)%columns
        row=(number-1)//columns
        x0=col*thumb_w
        y0=row*(thumb_h+header_h)
        draw.text((x0+8,y0+5), f"#{number:02d}   t={entry['elapsed_s']:.1f}s",
                  fill="black")
        draw.text((x0+8,y0+25),
                  f"x={entry['x']:.2f}  y={entry['y']:.2f}  yaw={entry['yaw_deg']:.0f} deg",
                  fill="black")
        with Image.open(session/entry["image_path"]) as src:
            thumbnail=ImageOps.contain(src.convert("RGB"),(thumb_w,thumb_h))
            sheet.paste(thumbnail, (x0+(thumb_w-thumbnail.width)//2,
                                    y0+header_h+(thumb_h-thumbnail.height)//2))
    sheet.save(destination)


def write_samples_csv(path: Path, samples: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["sample_number"] + list(samples[0]))
        writer.writeheader()
        writer.writerows({"sample_number":i, **entry}
                         for i,entry in enumerate(samples,1))


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--session", type=Path, required=True)
    ap.add_argument("--world", type=Path,
                    default=Path.home()/ "youbot_sim_ws/src/aws-robomaker-small-house-world/worlds/small_house.world")
    ap.add_argument("--output", type=Path,
                    default=root/"results/exp022_small_house/house_survey_001")
    ap.add_argument("--samples", type=int, default=16)
    args=ap.parse_args()
    session=args.session.expanduser().resolve()
    if not session.name.startswith("house_survey_"):
        ap.error("Use only exploratory 'house_survey_*' recordings. Never read test/query GT for map authoring.")
    if not 1 <= args.samples <= 32:
        ap.error("--samples must be 1..32")
    if not args.world.is_file():
        ap.error("AWS world missing: "+str(args.world))
    output=args.output.expanduser().resolve()
    if output == session or output.is_relative_to(session):
        ap.error("Output must be separate from original recordings")
    report,aligned,gt=collect_survey(session)
    landmarks=landmarks_from_world(args.world)
    samples=choose_frames(aligned,args.samples)
    output.mkdir(parents=True,exist_ok=True)
    plot_trajectory(gt,landmarks,samples,output/"house_overview.png")
    plot_trajectory(gt,landmarks,samples,output/"trajectory_zoom.png",zoom=True)
    make_contact_sheet(session,samples,output/"camera_contact_sheet.png")
    write_samples_csv(output/"sampled_frames.csv",samples)
    report["sampled_camera_frames"]=len(samples)
    report["world_model_origins"]=len(landmarks)
    report["outputs"]=["house_overview.png","trajectory_zoom.png",
                       "camera_contact_sheet.png","sampled_frames.csv"]
    (output/"survey_summary.json").write_text(
        json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":
    try:
        main()
    except (OSError, ValueError, ET.ParseError, ImportError) as exc:
        raise SystemExit("ERROR: " + str(exc)) from exc
