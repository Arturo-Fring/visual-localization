"""Снять восемь направлений на сертифицированных узлах глобальной карты."""
import argparse
import json
import math
from pathlib import Path
import sys
import tempfile

import bpy

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lab_capture_dust2 import ROOT, record
from lab_dust2_global_graph import certified_graph
from uirs.research.lab import hash_file, write_json


def read(path):
    """Загрузить JSON артефакта."""
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/".lab/dust2/global-survey")
    parser.add_argument("--audit",type=Path,default=ROOT/".lab/dust2/global-audit-connected.json")
    parser.add_argument("--config",type=Path,default=ROOT/"configs/scenarios/dust2-global-study.json")
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
    args.output = args.output.resolve()
    spec,audit = read(args.config),read(args.audit)
    nodes,edges,stats = certified_graph(audit,spec)
    scene_path = Path(bpy.data.filepath)
    if hash_file(scene_path)!=audit["scene_sha256"] or args.output.exists():
        raise ValueError("Нужны проверенная сцена и новый каталог")
    config = read(ROOT/"configs/scenarios/dust2-original-extended.json")
    config["render"].update(samples=8,texture_limit="256")
    visual = [o for o in bpy.data.collections["VISUAL"].objects if o.type=="MESH"]
    for collection in bpy.data.collections:
        collection.hide_render = collection.hide_viewport = collection.name!="VISUAL"
    for obj in bpy.data.objects:
        obj.hide_render = obj not in visual
    bpy.context.view_layer.update()
    poses = {"reference":{"frames":[]},"query":{"frames":[]}}
    mapping = {}
    center_height = config["robot"]["camera_height_m"]
    for i,(ident,node) in enumerate(nodes.items()):
        role = "reference" if i<len(nodes)//2 else "query"
        frames = poses[role]["frames"]
        x,y,z = node["xyz_m"]
        indices = list(range(len(frames),len(frames)+8))
        mapping[ident] = {"role":role,"indices":indices,"yaw_deg":list(range(0,360,45))}
        for degrees in range(0,360,45):
            frames.append({"xyz_rpy":[x,y,z+center_height,0.,math.radians(4),math.radians(degrees)],
                           "slope_deg":None,"floor_residual_m":None,"nav_delta_m":None})
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp)/"survey"
        (stage/"simulation").mkdir(parents=True)
        record(bpy.context.scene,visual,poses,config,stage,args.output,True,None,strict_depth=False)
        write_json(stage/"simulation"/"survey.json",{"nodes":nodes,"edges":edges,"graph_audit":stats,
                   "observations":mapping,"render":config["render"],"audit_sha256":hash_file(args.audit)})
        stage.rename(args.output)


if __name__=="__main__":
    main()
