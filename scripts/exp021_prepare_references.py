#!/usr/bin/env python3
"""Label reference frames ONCE using eval-only GT and a predeclared place map.

Only for map/reference creation; NEVER call this from online inference.
"""
from __future__ import annotations

import argparse
import csv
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
            raise ValueError("No reference images for node %s; drive closer in reference run" % name)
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
    a=p.parse_args()
    if not 1<=a.max_per_node<=20 or not .1<=a.min_interval<=30:
        p.error("invalid selection parameters")
    session=a.reference_session.resolve()
    manifest=session/"references.csv"
    if manifest.exists():
        raise RuntimeError("Not overwriting reference manifest: "+str(manifest))
    result=make_references(session,a.map,manifest,a.max_per_node,a.min_interval)
    print("Saved",manifest,"with",len(result),"frames from",len(set(r["node_id"] for r in result)),"places")


if __name__=="__main__":
    main()
