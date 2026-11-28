#!/usr/bin/env python3
"""Preflight review of the provisional Gazebo place graph vs SDF obstacles.

This is a map-authoring tool: NEVER use GT/world geometry as VPR input.
A clear geometric segment is not a verified traversable edge.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uirs.topology import TopologicalMap


def sdf_pose(text):
    values = [float(x) for x in (text or "0 0 0 0 0 0").split()]
    if len(values) != 6:
        raise ValueError("Expected six SDF pose values")
    if not all(math.isfinite(x) for x in values):
        raise ValueError("Non-finite SDF pose")
    return values


def parse_world_obstacles(path):
    """Read axis-aligned ground footprints of static collision boxes."""
    world = ET.parse(path).getroot()
    obstacles = []
    for model in world.findall("./world/model"):
        if model.findtext("static", "false").strip().lower() != "true":
            continue
        mp = sdf_pose(model.findtext("pose"))
        for link in model.findall("./link"):
            lp = sdf_pose(link.findtext("pose"))
            for coll in link.findall("./collision"):
                box = coll.find("./geometry/box/size")
                if box is None:
                    continue
                dims = [float(x) for x in box.text.split()]
                if len(dims) != 3 or min(dims) <= 0:
                    raise ValueError("Bad SDF box: " + model.get("name", "?"))
                cp = sdf_pose(coll.findtext("pose"))
                # Current world has no rotated links/boxes. Refuse to silently
                # misrepresent a future rotated obstacle as axis-aligned.
                if any(abs(p[5]) > 1e-9 or abs(p[3]) > 1e-9 or abs(p[4]) > 1e-9
                       for p in (mp, lp, cp)):
                    raise ValueError("Rotated obstacle needs polygon handling: "
                                     + model.get("name", "?"))
                x, y = mp[0]+lp[0]+cp[0], mp[1]+lp[1]+cp[1]
                sx, sy = dims[0], dims[1]
                obstacles.append({
                    "name": model.get("name", "unnamed"),
                    "center_xy_m": [x,y],
                    "size_xy_m": [sx,sy],
                    "bounds_xy_m": [x-sx/2,x+sx/2,y-sy/2,y+sy/2],
                })
    return obstacles


def within_box(x, y, bounds, clearance):
    a,b,c,d = bounds
    return a-clearance <= x <= b+clearance and c-clearance <= y <= d+clearance



def zone_overlaps_box(center, radius, bounds, clearance=0):
    """Warn when *any part* of a place's circular zone may be obstructed."""
    a,b,c,d=bounds
    dx=max(a-clearance-center[0],0,center[0]-(b+clearance))
    dy=max(c-clearance-center[1],0,center[1]-(d+clearance))
    return math.hypot(dx,dy)<=radius



def crosses_box(p, q, bounds, clearance=0):
    """Liang-Barsky clipping for axis-aligned collision rectangle."""
    a,b,c,d = bounds
    a-=clearance
    b+=clearance
    c-=clearance
    d+=clearance
    dx,dy=q[0]-p[0],q[1]-p[1]
    low,high=0.0,1.0
    for axis_delta, p0, left, right in ((dx,p[0],a,b),(dy,p[1],c,d)):
        if abs(axis_delta)<1e-12:
            if p0 < left or p0 > right:
                return False
            continue
        t0=(left-p0)/axis_delta
        t1=(right-p0)/axis_delta
        low=max(low,min(t0,t1))
        high=min(high,max(t0,t1))
        if low > high:
            return False
    return True


def inspect_map(graph, obstacles, clearance):
    if not 0 <= clearance <= 1:
        raise ValueError("clearance must be within [0,1] m")
    nodes={}
    for name, node in graph.nodes.items():
        anchor=node.get("anchor_xy_m")
        radius=node.get("radius_m")
        if (not isinstance(anchor,list) or len(anchor)!=2 or
                any(not isinstance(v,(int,float)) or not math.isfinite(v) for v in anchor) or
                not isinstance(radius,(int,float)) or radius <= 0):
            raise ValueError("Invalid or missing geometric place definition: "+name)
        blocked=[o["name"] for o in obstacles if within_box(
            anchor[0],anchor[1],o["bounds_xy_m"],clearance)]
        zone_overlap=[o["name"] for o in obstacles if zone_overlaps_box(
            anchor,radius,o["bounds_xy_m"],clearance)]
        nodes[name]={"center_xy_m":anchor,"radius_m":radius,
                     "anchor_clearance_ok":not blocked,
                     "nearby_inflated_collisions":blocked,
                     "zone_may_overlap_inflated_collisions":zone_overlap}
    edges=[]
    for edge in graph.edges:
        a,b=edge["source"],edge["target"]
        blockers=[o["name"] for o in obstacles
                  if crosses_box(nodes[a]["center_xy_m"],
                                 nodes[b]["center_xy_m"],
                                 o["bounds_xy_m"],clearance)]
        edges.append({"source":a,"target":b,"cost":edge["cost"],
                      "straight_segment_clear":not blockers,
                      "straight_segment_blocked_by":blockers,
                      "traversal_verified":False})
    return {"robot_clearance_margin_m":clearance,
            "obstacles":obstacles,"nodes":nodes,"edges":edges,
            "warning":"A collision-free straight line is NOT proof of traversability. "
                      "Map edges need validation by measured robot traversal."}


def draw_map(graph, report, output, trajectory=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Circle
    fig,ax=plt.subplots(figsize=(9,7))
    for obj in report["obstacles"]:
        x0,x1,y0,y1=obj["bounds_xy_m"]
        ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,lw=2))
        ax.text((x0+x1)/2,(y0+y1)/2,obj["name"],ha="center",va="center",fontsize=9)
    for edge in report["edges"]:
        p=graph.nodes[edge["source"]]["anchor_xy_m"]
        q=graph.nodes[edge["target"]]["anchor_xy_m"]
        ax.plot([p[0],q[0]],[p[1],q[1]],linestyle="--",alpha=.5)
    for name,node in graph.nodes.items():
        x,y=node["anchor_xy_m"]
        ax.add_patch(Circle((x,y),node["radius_m"],fill=False,linestyle=":"))
        ax.plot(x,y,"o")
        # Keep long place labels away from furniture and each other.
        if name in ("cabinet_approach", "table_approach"):
            ax.annotate(name.replace("_", " "), (x,y), xytext=(-8,11),
                        textcoords="offset points", ha="right", va="bottom",
                        fontsize=9)
        else:
            ax.annotate(name.replace("_", " "), (x,y), xytext=(7,9),
                        textcoords="offset points", ha="left", va="bottom",
                        fontsize=9)
    if trajectory:
        ax.plot([p[0] for p in trajectory],[p[1] for p in trajectory],
                lw=1.5,label="Reference GT — map authoring only")
        ax.legend()
    ax.set_aspect("equal",adjustable="datalim")
    ax.set(xlabel="world X [m]",ylabel="world Y [m]",
           title="Gazebo world / provisional topological map")
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output,dpi=180)
    plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--map",type=Path,default=ROOT/"examples/gazebo_room_v1/map.json")
    ap.add_argument("--world",type=Path,
                    default=ROOT/"robot/ros1/uirs_youbot_sim/worlds/first_room.world")
    ap.add_argument("--reference-session",type=Path,
                    help="OPTIONAL: map-authoring reference GT; never query/test GT")
    ap.add_argument("--clearance",type=float,default=.32,
                    help="illustrative obstacle buffer around robot anchor (m)")
    ap.add_argument("--output",type=Path,default=ROOT/"results/exp021_gazebo/map_review")
    ap.add_argument("--no-plot",action="store_true")
    args=ap.parse_args()
    graph=TopologicalMap.from_file(args.map)
    report=inspect_map(graph,parse_world_obstacles(args.world),args.clearance)
    trajectory=None
    if args.reference_session is not None:
        from exp021_prepare_references import inspect_coverage,load_csv
        session=args.reference_session.resolve()
        report["reference_coverage"]=inspect_coverage(session,graph)
        data=load_csv(session/"evaluation/ground_truth.csv")
        trajectory=[(float(row["x"]),float(row["y"])) for row in data]
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"map_review.json").write_text(
        json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    if not args.no_plot:
        draw_map(graph,report,args.output/"world_map.png",trajectory)
    print(json.dumps({
        "nodes":{n:{"anchor_clearance_ok":v["anchor_clearance_ok"],
                    "zone_may_overlap_collisions":v[
                        "zone_may_overlap_inflated_collisions"]}
                 for n,v in report["nodes"].items()},
        "straight_edges_clear":sum(e["straight_segment_clear"] for e in report["edges"]),
        "edges_total":len(report["edges"]),
        "reference_coverage":({n:p["labeled_camera_frames"]
            for n,p in report["reference_coverage"]["places"].items()}
            if "reference_coverage" in report else None),
        "output":str(args.output),
        "warning":report["warning"],
    },ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
