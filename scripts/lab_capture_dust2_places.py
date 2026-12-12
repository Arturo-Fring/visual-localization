"""Снять четыре стратегии на проверенных участках прежнего проезда."""
import argparse
import json
import math
from pathlib import Path
import sys
import tempfile

import bpy
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lab_capture_dust2 import ROOT, record
from uirs.research.lab import write_json


def read(path):
    """Загрузить метаданные эксперимента."""
    return json.loads(path.read_text())


def make_plan(floor, center, start, yaw, settings=None):
    """Составить четыре плана из двенадцати поз с одной оптикой."""
    settings = settings or {}
    edge_count = settings.get("section_edges",8)
    if start < 0 or edge_count < 1 or start + edge_count >= len(floor):
        raise ValueError("Участок выходит за пределы проверенного проезда")
    section = floor[start:start+edge_count+1]
    distance = np.r_[0,np.cumsum(np.linalg.norm(np.diff(section[:,:2],axis=0),axis=1))]
    def along(fractions):
        fractions = np.asarray(fractions,dtype=float)
        if not np.all((0<=fractions)&(fractions<=1)):
            raise ValueError("Позиции должны оставаться на проверенном участке")
        s = fractions*distance[-1]
        return np.column_stack([np.interp(s,distance,section[:,i]) for i in range(3)])
    def shots(points, angles):
        return [[*p,math.radians(a)] for p in points for a in angles]
    s = np.asarray(settings.get("D_fractions",np.linspace(.025,.975,12)))
    edges = np.clip(np.searchsorted(distance,s*distance[-1],side="right")-1,0,len(section)-2)
    tangents = section[edges+1,:2]-section[edges,:2]
    if not np.all(np.diff(s)>0):
        raise ValueError("Позиции D должны следовать по направлению проезда")
    plan = {
        "A":shots([center],settings.get("A_yaw_deg",list(range(0,360,30)))),
        "B":shots(along(settings.get("B_fractions",[0,.5,1])),
                  [yaw+a for a in settings.get("B_yaw_offsets_deg",[0,90,180,270])]),
        "C":shots(along(settings.get("C_fractions",np.linspace(0,1,6))),
                  [yaw+a for a in settings.get("C_yaw_offsets_deg",[90,270])]),
        "D":[[*p,a] for p,a in zip(along(s),np.arctan2(tangents[:,1],tangents[:,0]))],
    }
    if any(len(frames)!=12 for frames in plan.values()):
        raise ValueError("Бюджет сравнения требует 12 наблюдений в каждой стратегии")
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"configs/scenarios/dust2-place-study.json")
    parser.add_argument("--output", type=Path, default=ROOT/".lab/dust2/place-study")
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
    args.output = args.output.resolve()
    if args.output.exists() or Path(bpy.data.filepath).resolve()!=ROOT.parent/"assets/dust2/dust2_layers.blend":
        raise ValueError("Нужны новый каталог и исходная сцена dust2_layers.blend")
    source = ROOT/".lab/dust2/original-extended/simulation"
    topology = read(ROOT/".lab/dust2/topology-demo/design.json")
    study = read(args.config)
    config = read(source/"config.json")
    floor = np.array(read(source/"routes.json")[topology["route"]]["floor_xyz_m"])
    nodes = {n["id"]:n for n in topology["nodes"]}
    scene = bpy.context.scene
    visual = [o for o in bpy.data.collections["VISUAL"].objects if o.type=="MESH"]
    for collection in bpy.data.collections:
        collection.hide_render = collection.hide_viewport = collection.name!="VISUAL"
    for obj in bpy.data.objects:
        obj.hide_render = obj not in visual
    bpy.context.view_layer.update()
    roles = {}
    manifest = {}
    for role, node in zip(("reference","query"),study["nodes"],strict=True):
        center = floor[nodes[node["id"]]["waypoint"]]
        plans = make_plan(floor,center,node["approach_waypoint"],node["section_yaw_deg"],
                          {**study.get("strategy_settings",{}),**node.get("strategy_settings",{})})
        poses = []
        strategies = {}
        for name,plan in plans.items():
            indices = []
            for x,y,z,yaw in plan:
                q = [float(v) for v in (x,y,z+config["robot"]["camera_height_m"],0,math.radians(4),yaw%(2*math.pi))]
                match = next((i for i,p in enumerate(poses) if np.allclose(p,q,atol=1e-8,rtol=0)),None)
                if match is None:
                    match = len(poses)
                    poses.append(q)
                indices.append(match)
            strategies[name] = indices
        roles[role] = {"frames":[{"xyz_rpy":p,"slope_deg":None,"floor_residual_m":None,"nav_delta_m":None}
                                 for p in poses]}
        manifest[node["id"]] = {**node,"role":role,"strategies":strategies,"center_xyz":center.tolist()}
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp)/"study"
        (stage/"simulation").mkdir(parents=True)
        record(scene,visual,roles,config,stage,args.output,True,None,strict_depth=False)
        write_json(stage/"study.json", {**study,"nodes":manifest})
        stage.rename(args.output)


if __name__=="__main__":
    main()
