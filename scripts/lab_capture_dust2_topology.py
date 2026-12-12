"""Малый RGB-D захват демонстрационных камер на проверенных точках проезда."""
import argparse
import json
import math
from pathlib import Path
import sys
import tempfile

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lab_capture_dust2 import ROOT, record
from uirs.research.lab import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"configs/scenarios/dust2-topology-demo.json")
    parser.add_argument("--output", type=Path, default=ROOT/".lab/dust2/topology-demo")
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
    args.output = args.output.resolve()
    if args.output.exists():
        raise FileExistsError(args.output)
    if Path(bpy.data.filepath).resolve() != ROOT.parent/"assets/dust2/dust2_layers.blend":
        raise ValueError("Откройте оригинальный dust2_layers.blend")
    source = ROOT/".lab/dust2/original-extended/simulation"
    design = json.loads(args.config.read_text())
    config = json.loads((source/"config.json").read_text())
    config["render"]["samples"] = 16
    route = json.loads((source/"routes.json").read_text())[design["route"]]
    floor = route["floor_xyz_m"]
    spec = design["capture"]
    nodes = {n["id"]:n for n in design["nodes"]}
    angles = sorted(set(range(0,360,30)) | set(range(0,360,45)))
    positions = [nodes[spec["yaw_node"]]["waypoint"]]
    captures = [(positions[0], a) for a in angles]
    spatial = spec["spatial_waypoints"]
    p, q = (floor[i] for i in (spatial[0], spatial[-1]))
    yaw = math.degrees(math.atan2(q[1]-p[1], q[0]-p[0]))
    def frame(index, angle):
        x,y,z = floor[index]
        return {"xyz_rpy":[x,y,z+config["robot"]["camera_height_m"],0,math.radians(4),math.radians(angle)],
                "slope_deg":None,"floor_residual_m":None,"nav_delta_m":None}
    routes = {"reference":{"frames":[frame(i,a) for i,a in captures]},
              "query":{"frames":[frame(i,yaw) for i in spatial]}}
    scene = bpy.context.scene
    visual = [o for o in bpy.data.collections["VISUAL"].objects if o.type=="MESH"]
    for collection in bpy.data.collections:
        collection.hide_render = collection.hide_viewport = collection.name!="VISUAL"
    for obj in bpy.data.objects:
        obj.hide_render = obj not in visual
    bpy.context.view_layer.update()
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp)/"capture"
        (stage/"simulation").mkdir(parents=True)
        record(scene, visual, routes, config, stage, args.output, True, None)
        write_json(stage/"design.json", design)
        write_json(stage/"angles.json", angles)
        stage.rename(args.output)


if __name__=="__main__":
    main()
