#!/usr/bin/env python3
"""Label reference frames ONCE using eval-only GT and a predeclared place map.

Only for map/reference creation; NEVER call this from online inference.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uirs.topology import TopologicalMap


def load_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def label_pose(x, y, graph):
    import math
    candidates = []
    for name, node in graph.nodes.items():
        xy = node.get("anchor_xy_m")
        radius = node.get("radius_m")
        if not (isinstance(xy,list) and len(xy)==2 and isinstance(radius,(float,int))):
            raise ValueError("Each map node needs anchor_xy_m=[x,y], radius_m")
        dist = math.hypot(x-xy[0], y-xy[1])
        if dist <= radius:
            candidates.append((dist, name))
    candidates.sort()
    if not candidates or (len(candidates)>1 and candidates[1][0]-candidates[0][0] < .1):
        return None  # outside every area, or near ambiguous border
    return candidates[0][1]


def closest_gt(truth, stamp, limit=.25):
    import bisect
    stamps = [float(r["stamp"]) for r in truth]
    j = bisect.bisect_left(stamps, stamp)
    candidates = [truth[k] for k in (j-1,j) if 0 <= k < len(truth)]
    if not candidates:
        return None
    result = min(candidates, key=lambda r: abs(float(r["stamp"])-stamp))
    return result if abs(float(result["stamp"])-stamp) <= limit else None


def inspect_coverage(session, graph):
    """Diagnostic report from REFERENCE session GT, never from test inference.

    The reference images are sampled at 2 Hz by default; count coverage at
    image timestamps, not just robot positions between recorded images.
    """
    frames = load_csv(session / "derived/frames.csv")
    truth = load_csv(session / "evaluation/ground_truth.csv")
    if not truth:
        raise ValueError("No evaluation-only ground truth in reference session")
    truth.sort(key=lambda r: float(r["stamp"]))
    raw_points = [
        (float(row["x"]), float(row["y"]), float(row["stamp"]))
        for row in truth
    ]
    sampled = []
    for frame in frames:
        stamp = float(frame["stamp"])
        pose = closest_gt(truth, stamp)
        if pose is not None:
            sampled.append({
                "x": float(pose["x"]), "y": float(pose["y"]),
                "stamp": stamp, "path": frame["image_path"],
            })
    if not sampled:
        raise ValueError("No camera frames aligned with GT (0.25 s tolerance)")
    assigned = {node: 0 for node in graph.nodes}
    ambiguous_or_outside = 0
    for pose in sampled:
        node = label_pose(pose["x"], pose["y"], graph)
        if node is None:
            ambiguous_or_outside += 1
        else:
            assigned[node] += 1
    places = {}
    for node_id, meta in graph.nodes.items():
        center = meta.get("anchor_xy_m")
        radius = meta.get("radius_m")
        if (not isinstance(center, list) or len(center) != 2 or
                not isinstance(radius, (int, float))):
            raise ValueError("Invalid map zone: " + node_id)
        distance = lambda p: math.hypot(p["x"] - center[0], p["y"] - center[1])
        closest_frame = min(sampled, key=distance)
        distance_from_gt = min(
            math.hypot(x-center[0], y-center[1]) for x, y, _ in raw_points
        )
        places[node_id] = {
            "center_xy_m": center, "radius_m": radius,
            "labeled_camera_frames": assigned[node_id],
            "closest_frame_distance_m": round(distance(closest_frame), 4),
            "closest_frame_xy_m": [round(closest_frame["x"], 4),
                                  round(closest_frame["y"], 4)],
            "closest_frame_sim_time_s": round(closest_frame["stamp"], 3),
            "closest_frame_path": closest_frame["path"],
            "ever_reached_zone_in_raw_GT": distance_from_gt <= radius,
            "closest_raw_GT_distance_m": round(distance_from_gt, 4),
        }
    return {
        "reference_session": session.name,
        "camera_frames": len(frames),
        "camera_frames_aligned_with_GT": len(sampled),
        "raw_GT_samples": len(raw_points),
        "raw_GT_x_range_m": [
            round(min(p[0] for p in raw_points), 4),
            round(max(p[0] for p in raw_points), 4),
        ],
        "raw_GT_y_range_m": [
            round(min(p[1] for p in raw_points), 4),
            round(max(p[1] for p in raw_points), 4),
        ],
        "unlabeled_or_boundary_frames": ambiguous_or_outside,
        "places": places,
        "note": "Reference/diagnostic GT only. Do not use query GT to modify the map.",
    }


def make_references(session, map_path, out_path, max_per_node=4, min_interval=1.0):
    import math
    graph = TopologicalMap.from_file(map_path)
    frames = load_csv(session/"derived/frames.csv")
    truth = load_csv(session/"evaluation/ground_truth.csv")
    if not frames or not truth:
        raise ValueError("Reference recording has no frames or evaluation GT")
    truth.sort(key=lambda r: float(r["stamp"]))
    candidates = {name:[] for name in graph.nodes}
    for frame in frames:
        stamp = float(frame["stamp"])
        gt = closest_gt(truth, stamp)
        if gt is None:
            continue
        label = label_pose(float(gt["x"]),float(gt["y"]),graph)
        if label is None:
            continue
        node = graph.nodes[label]
        distance = math.hypot(float(gt["x"])-node["anchor_xy_m"][0],
                              float(gt["y"])-node["anchor_xy_m"][1])
        candidates[label].append((distance, frame, float(gt["yaw"])))
    selected = []
    for name, rows in candidates.items():
        # Select spatially central images while keeping time diversity.
        for dist, frame, yaw in sorted(rows, key=lambda r:r[0]):
            if any(abs(float(frame["stamp"])-float(prev["timestamp"])) < min_interval
                   for prev in selected if prev["node_id"]==name):
                continue
            selected.append({
                "image_path":frame["image_path"], "node_id":name,
                "camera_yaw_deg": "%.4f" % (math.degrees(yaw)%360),
                "run_id": session.name, "timestamp":frame["stamp"],
            })
            if sum(row["node_id"]==name for row in selected) >= max_per_node:
                break
        if not any(item["node_id"]==name for item in selected):
            report = inspect_coverage(session, graph)
            place = report["places"][name]
            raise ValueError(
                "No reference images for node %s: closest image %.3f m "
                "from center (zone radius %.3f m), nearest camera sample "
                "at (%.3f, %.3f) and sim t=%.2f. Full coverage: "
                "rerun with --inspect. Do not relabel unvisited areas." %
                (name, place["closest_frame_distance_m"], place["radius_m"],
                 *place["closest_frame_xy_m"],
                 place["closest_frame_sim_time_s"])
            )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=["image_path","node_id","camera_yaw_deg","run_id","timestamp"])
        writer.writeheader()
        writer.writerows(sorted(selected,key=lambda row:(row["node_id"],row["timestamp"])))
    from uirs.topology import load_references
    load_references(out_path,graph,check_images=True)
    return selected


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference-session",required=True,type=Path)
    p.add_argument("--map",required=True,type=Path)
    p.add_argument("--max-per-node",type=int,default=4)
    p.add_argument("--min-interval",type=float,default=1.0)
    p.add_argument("--inspect",action="store_true",
                   help="Print per-zone coverage from ref GT without creating references.csv")
    a=p.parse_args()
    if not 1<=a.max_per_node<=20 or not .1<=a.min_interval<=30:
        p.error("invalid selection parameters")
    session=a.reference_session.resolve()
    manifest=session/"references.csv"
    if a.inspect:
        graph = TopologicalMap.from_file(a.map)
        print(json.dumps(inspect_coverage(session, graph), indent=2,
                         ensure_ascii=False))
        return
    if manifest.exists():
        raise RuntimeError("Not overwriting reference manifest: "+str(manifest))
    result=make_references(session,a.map,manifest,a.max_per_node,a.min_interval)
    print("Saved",manifest,"with",len(result),"frames from",len(set(r["node_id"] for r in result)),"places")


if __name__=="__main__":
    main()
