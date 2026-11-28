#!/usr/bin/env python3
"""Plot EXP-021 trajectory, ground truth and causal place posteriors.

Offline evaluation ONLY, after exp021_gazebo_vpr_odometry.py has finished.
Gazebo GT never feeds the VPR/graph/odometry inference stage.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from uirs.topology import TopologicalMap
from exp021_review_map import inspect_map,parse_world_obstacles,draw_map

METHODS=("image_only","graph_only","odometry_fused")


def read_csv(path):
    with Path(path).open(newline="",encoding="utf-8") as file:
        return list(csv.DictReader(file))


def nearest_time(rows, t, limit=.25):
    """Select nearest time sample; reject missing or stale synchronization."""
    if not rows:
        return None
    stamps=[float(row["stamp"]) for row in rows]
    i=bisect.bisect_left(stamps,t)
    candidates=(rows[k] for k in (i-1,i) if 0 <= k < len(rows))
    result=min(candidates,key=lambda r:abs(float(r["stamp"])-t),default=None)
    if result is None or abs(float(result["stamp"])-t)>limit:
        return None
    return result


def align_odometry(odom, gt):
    """Align a whole odometry run by ONE initial SE(2) transformation.

    Uses true pose only at the first matched sample, for plotting/evaluation.
    No future GT information or per-point registration is used.
    """
    if not odom or not gt:
        raise ValueError("Need both non-empty odometry and evaluation GT")
    odom=sorted(odom,key=lambda r:float(r["stamp"]))
    gt=sorted(gt,key=lambda r:float(r["stamp"]))
    match=None
    first=None
    for row in odom:
        point=nearest_time(gt,float(row["stamp"]))
        if point is not None:
            match,first=point,row
            break
    if match is None:
        raise ValueError("No overlapping odom and GT timestamps")
    a=float(match["yaw"])-float(first["yaw"])
    c,s=math.cos(a),math.sin(a)
    x0=float(match["x"])-c*float(first["x"])+s*float(first["y"])
    y0=float(match["y"])-s*float(first["x"])-c*float(first["y"])
    aligned=[]
    for row in odom:
        x,y=float(row["x"]),float(row["y"])
        aligned.append({
            "stamp":float(row["stamp"]),
            "x":x0+c*x-s*y,
            "y":y0+s*x+c*y,
            "yaw":math.atan2(math.sin(float(row["yaw"])+a),
                             math.cos(float(row["yaw"])+a)),
        })
    return aligned


def trajectory_error(aligned_odom, gt, max_dt=.25):
    """Evaluation only, with strictly time-synchronized nearest samples."""
    truth=sorted(gt,key=lambda r:float(r["stamp"]))
    odom=sorted(aligned_odom,key=lambda r:float(r["stamp"]))
    # Sample at GT rate to avoid overcounting 800-Hz odometry.
    errors=[]
    for pose in truth:
        matching=nearest_time(odom,float(pose["stamp"]),max_dt)
        if matching is None:
            continue
        error=math.hypot(float(matching["x"])-float(pose["x"]),
                         float(matching["y"])-float(pose["y"]))
        errors.append(error)
    return {
        "gt_samples_total":len(truth),
        "time_matched_gt_samples":len(errors),
        "xy_error_mean_m":round(statistics.mean(errors),5) if errors else None,
        "xy_error_max_m":round(max(errors),5) if errors else None,
        "note":"Trajectory aligned once by initial 2D pose for evaluation; "
               "GT is not used by the localization algorithm.",
    }


def validate_posteriors(rows, graph):
    nodes=set(graph.nodes)
    series={method:{n:[] for n in graph.nodes} for method in METHODS}
    frames={method:{} for method in METHODS}
    for row in rows:
        method,node=row.get("method"),row.get("node_id")
        if method not in series or node not in nodes:
            raise ValueError("Unknown method or graph node in posteriors.csv")
        stamp=float(row["stamp"])
        value=float(row["posterior"])
        if not math.isfinite(stamp) or not math.isfinite(value) or not 0<=value<=1:
            raise ValueError("Invalid posterior row")
        key=(stamp,row["frame"])
        if key not in frames[method]:
            frames[method][key]=set()
        if node in frames[method][key]:
            raise ValueError("Duplicate posterior row")
        frames[method][key].add(node)
        series[method][node].append((stamp,value))
    frame_groups=[set(by_frame) for by_frame in frames.values()]
    if not frame_groups[0] or any(group!=frame_groups[0] for group in frame_groups):
        raise ValueError("Incomplete or mismatched method-frame groups")
    for method in METHODS:
        sums={}
        for node,pairs in series[method].items():
            for stamp,prob in pairs:
                sums[stamp]=sums.get(stamp,0.0)+prob
        for frame,seen in frames[method].items():
            if seen!=nodes or abs(sums[frame[0]]-1.0)>.005:
                raise ValueError("Incomplete posterior distribution for "+str(frame))
        for node in graph.nodes:
            series[method][node].sort()
    return series


def plot_trajectory(graph, obstacles, gt, odom, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle,Circle

    fig,ax=plt.subplots(figsize=(10,7))
    for obj in obstacles:
        xmin,xmax,ymin,ymax=obj["bounds_xy_m"]
        ax.add_patch(Rectangle((xmin,ymin),xmax-xmin,ymax-ymin,fill=False,lw=2))
        ax.text((xmin+xmax)/2,(ymin+ymax)/2,obj["name"],
                ha="center",va="center",fontsize=8)
    for edge in graph.edges:
        a=graph.nodes[edge["source"]]["anchor_xy_m"]
        b=graph.nodes[edge["target"]]["anchor_xy_m"]
        ax.plot([a[0],b[0]],[a[1],b[1]],linestyle=":",alpha=.65)
    for node in graph.nodes.values():
        center=node["anchor_xy_m"]
        ax.add_patch(Circle(center,node["radius_m"],fill=False,linestyle="--"))
        ax.annotate(node["id"],center,xytext=(5,5),textcoords="offset points")
    ax.plot([float(row["x"]) for row in gt],
            [float(row["y"]) for row in gt],lw=2,label="Gazebo GT (evaluation)")
    # Plot at most ~2000 odometry points so huge sessions remain responsive.
    step=max(1,len(odom)//2000)
    route=odom[::step]
    ax.plot([row["x"] for row in route],[row["y"] for row in route],
            lw=1.2,label="Wheel odometry (initially SE(2)-aligned)")
    if gt:
        ax.plot(float(gt[0]["x"]),float(gt[0]["y"]),"o",label="GT start")
    ax.set_aspect("equal",adjustable="datalim")
    ax.grid(alpha=.2)
    ax.set(title="EXP-021 | robot path and known places",
           xlabel="world X [m]",ylabel="world Y [m]")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out,dpi=180)
    plt.close(fig)


def plot_probabilities(method,series,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(11,5))
    t0=min(pairs[0][0] for pairs in series[method].values() if pairs)
    for node,pairs in series[method].items():
        if not pairs:
            continue
        ax.plot([t-t0 for t,_ in pairs],[p for _,p in pairs],
                label=node,lw=1.7)
    ax.set(title="EXP-021 | "+method+" | relative node posterior (uncalibrated)",
           xlabel="elapsed simulation time [s]",
           ylabel="relative posterior mass",ylim=(-.03,1.03))
    ax.grid(alpha=.2)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out,dpi=180)
    plt.close(fig)


def plot_node_timeline(labeled,graph,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nodes=sorted(graph.nodes)
    y={name:i for i,name in enumerate(nodes)}
    t0=float(labeled[0]["stamp"])
    t=[float(row["stamp"])-t0 for row in labeled]
    fig,ax=plt.subplots(figsize=(12,5.5))
    for name,offset,style in (
        ("ground_truth_node_id",0.0,"-"),
        ("image_only",.10,":"),
        ("graph_only",.20,"--"),
        ("odometry_fused",.30,"-.")):
        xs,ys=[],[]
        for value,row in zip(t,labeled):
            node=row.get(name)
            if node in y:
                xs.append(value)
                ys.append(y[node]+offset)
            else:
                xs.append(value)
                ys.append(float("nan"))
        ax.plot(xs,ys,label=name,linestyle=style,marker=".",markersize=2)
    ax.set(yticks=list(range(len(nodes))),yticklabels=nodes,
           xlabel="elapsed simulation time [s]",ylabel="map node",
           title="EXP-021 | actual place vs predictions (unlabeled GT omitted)")
    ax.grid(alpha=.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out,dpi=180)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment",required=True,type=Path)
    p.add_argument("--query-session",required=True,type=Path)
    p.add_argument("--map",type=Path,
                   default=ROOT/"examples/gazebo_room_v1/map.json")
    p.add_argument("--world",type=Path,
                   default=ROOT/"robot/ros1/uirs_youbot_sim/worlds/first_room.world")
    p.add_argument("--output",type=Path,
                   help="default: <experiment>/figures")
    args=p.parse_args()
    out=args.output or args.experiment/"figures"
    output=out.resolve()
    exp=args.experiment.resolve()
    query=args.query_session.resolve()
    graph=TopologicalMap.from_file(args.map)
    info=json.loads((exp/"config.json").read_text(encoding="utf-8"))
    if (Path(info["query_session"]).resolve()!=query or
            Path(info["map_file"]).resolve()!=args.map.resolve()):
        raise ValueError("Experiment config/query/map do not match arguments")
    odom=read_csv(query/"derived/odom.csv")
    gt=read_csv(query/"evaluation/ground_truth.csv")
    posterior=read_csv(exp/"posteriors.csv")
    if not gt or not odom or not posterior:
        raise ValueError("Incomplete EXP-021 or missing evaluation GT")
    series=validate_posteriors(posterior,graph)
    aligned=align_odometry(odom,gt)
    report=trajectory_error(aligned,gt)
    output.mkdir(parents=True,exist_ok=True)
    obstacles=parse_world_obstacles(args.world)
    plot_trajectory(graph,obstacles,gt,aligned,output/"trajectory.png")
    for method in METHODS:
        plot_probabilities(method,series,output/("probabilities_"+method+".png"))
    label_file=exp/"evaluation/labeled_predictions.csv"
    if label_file.is_file():
        labels=read_csv(label_file)
        if labels:
            plot_node_timeline(labels,graph,output/"node_timeline.png")
    report.update({
        "experiment":str(exp),"query_session":str(query),
        "images":["trajectory.png"]+
                 ["probabilities_"+m+".png" for m in METHODS]+
                 (["node_timeline.png"] if label_file.is_file() else []),
        "gt_visible_during_inference":False,
        "evaluation_only":True,
    })
    (output/"visualization_summary.json").write_text(
        json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError,KeyError,RuntimeError) as exc:
        print("ERROR:",exc,file=sys.stderr)
        sys.exit(1)
