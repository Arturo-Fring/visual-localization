"""Проверка коротких перемычек между компонентами глобальной карты."""
import argparse
from collections import defaultdict
from itertools import product
import json
import math
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Matrix

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lab_capture_dust2 import ROOT
from lab_dust2_assets import GLTF_TO_WORLD, SOURCE_TO_GLTF, audit_assets
from lab_dust2_geometry import DOWN, classify, inspect_route, intersects_slab, mesh_layer, tree
from uirs.research.lab import write_json


def candidates(audit,limit):
    """Перебрать короткие отрезки между физически проверенными компонентами."""
    position = {k:np.asarray(p) for k,p in audit["vertices"].items()}
    adj = defaultdict(list)
    for row in audit["edges"]:
        a,b = row["ends"]
        adj[a].append(b)
        adj[b].append(a)
    groups = {}
    sizes = {}
    for key in adj:
        if key in groups:
            continue
        queue = [key]
        groups[key] = key
        for a in queue:
            for b in adj[a]:
                if b not in groups:
                    groups[b] = key
                    queue.append(b)
        sizes[key] = len(queue)
    bins = defaultdict(list)
    for a,p in position.items():
        bins[tuple(np.floor(p[:2]/limit).astype(int))].append(a)
    pairs = defaultdict(list)
    for (i,j),items in bins.items():
        for di,dj in product((-1,0,1),repeat=2):
            for a in items:
                for b in bins.get((i+di,j+dj),()):
                    ga,gb = groups[a],groups[b]
                    if ga>=gb or min(sizes[ga],sizes[gb])<15:
                        continue
                    delta = position[a]-position[b]
                    d = np.linalg.norm(delta[:2])
                    if .08<=d<=limit and abs(delta[2])<=math.tan(math.radians(8))*d+.02:
                        pairs[ga,gb].append((float(d),a,b))
    return position,[sorted(rows)[:50] for rows in pairs.values()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit",type=Path,default=ROOT/".lab/dust2/global-audit-expanded.json")
    parser.add_argument("--output",type=Path,default=ROOT/".lab/dust2/global-audit-connected.json")
    parser.add_argument("--max-length",type=float,default=3.0)
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
    audit = json.loads(args.audit.read_text())
    root = ROOT.parent/"assets/dust2"
    report,groups,_,_,props = audit_assets(root)
    if Path(bpy.data.filepath).resolve()!=root/"dust2_layers.blend" or audit["scene_sha256"]!=report["sha256"]["dust2_layers.blend"]:
        raise ValueError("Геометрия не совпадает с аудитом")
    physical,_ = classify(bpy.data.collections["COLLISION"].objects,groups)
    view = [o for o in bpy.data.collections["VISUAL"].objects if o.type=="MESH"]
    transform = np.eye(4)
    transform[:3,:3] = GLTF_TO_WORLD@SOURCE_TO_GLTF@GLTF_TO_WORLD.T
    for obj in physical:
        if np.allclose(obj.matrix_world,np.eye(4),atol=1e-6):
            obj.matrix_world = Matrix(transform)
        elif not np.allclose(obj.matrix_world,transform,atol=1e-6):
            raise ValueError(f"Неизвестная матрица {obj.name}")
    world = tree(mesh_layer(physical))
    entities = [(tree(layer),layer[0]) for layer in props]
    positions, proposals = candidates(audit,args.max_length)
    added = []
    for rows in proposals:
        for d,a,b in rows:
            expected = np.linspace(positions[a],positions[b],math.ceil(d/.08)+1)
            result,_ = inspect_route(expected[:,:2],expected[:,2],world,None,audit["robot"])
            if result is None:
                continue
            xyz,boxes,_ = result
            if max(np.linalg.norm(xyz[0]-positions[a]),np.linalg.norm(xyz[-1]-positions[b]))>.025:
                continue
            crop = np.array([xyz.min(axis=0)-[1,1,.4],xyz.max(axis=0)+[1,1,1.1]])
            visible = mesh_layer(view,crop)
            scene = tree(visible)
            floor = [scene.ray_cast(p+[0,0,.24],DOWN,.44)[0] for p in xyz]
            if any(hit is None or abs(hit.z-p[2])>.10 for p,hit in zip(xyz,floor)):
                continue
            physical_points = mesh_layer(physical,crop)[0]
            if any(intersects_slab(scene,visible[0],box) or
                   any(intersects_slab(bvh,pts,box) for bvh,pts in entities) or
                   np.any(((physical_points>=box[0])&(physical_points<=box[1])).all(axis=1)) for box in boxes):
                continue
            added.append({"ends":[a,b],"xyz":xyz.tolist(),"method":"physical_gap_check"})
            break
    write_json(args.output,{**audit,"edges":[*audit["edges"],*added],"verified_connectors":len(added)})
    print(f"Проверено групп кандидатов: {len(proposals)}. Подтверждено перемычек: {len(added)}",flush=True)


if __name__=="__main__":
    main()
