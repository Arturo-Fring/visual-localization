"""Проверка глобальной решётки проездов без съёмки."""
import argparse
from collections import Counter, defaultdict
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
from lab_dust2_geometry import (classify, inspect_route, intersects_slab, mesh_layer, tree)
from uirs.research.lab import write_json


def sample_grid(layer, step, origin):
    """Получить кандидаты с поверхности NavMesh, включая разные этажи."""
    vertices, faces = layer
    result = defaultdict(list)
    for tri in vertices[faces]:
        a,b,c = tri
        basis = np.stack((b[:2]-a[:2],c[:2]-a[:2]),axis=1)
        if abs(np.linalg.det(basis))<1e-8:
            continue
        lo = np.ceil((tri[:,:2].min(axis=0)-origin)/step).astype(int)
        hi = np.floor((tri[:,:2].max(axis=0)-origin)/step).astype(int)
        inv = np.linalg.inv(basis)
        for i in range(lo[0],hi[0]+1):
            for j in range(lo[1],hi[1]+1):
                xy = origin+step*np.array([i,j])
                u,v = inv@(xy-a[:2])
                if min(u,v,1-u-v)>=-1e-5:
                    z = float(a[2]+u*(b[2]-a[2])+v*(c[2]-a[2]))
                    if not any(abs(z-old)<.09 for old in result[i,j]):
                        result[i,j].append(z)
    return {key:sorted(levels) for key,levels in result.items()}


def audit(scene, visual, physical, nav_obj, props, robot, step, origin, nav_delta_limit):
    """Проверить опору и пересечения для каждого ребра кандидата."""
    nav_layer = mesh_layer(nav_obj)
    nav = tree(nav_layer)
    world = tree(mesh_layer(physical))
    candidates = sample_grid(nav_layer,step,origin)
    tiles = defaultdict(list)
    for key in candidates:
        tiles[key[0]//16,key[1]//16].append(key)
    entities = [(tree(layer),layer[0]) for layer in props]
    positions, edges, rejected = {}, [], Counter()
    for tile, points in sorted(tiles.items()):
        z = [h for key in points for h in candidates[key]]
        xy = origin+step*16*np.array(tile)
        crop = np.array([[*(xy-1.6),min(z)-1.],[*(xy+16*step+1.6),max(z)+1.4]])
        view = mesh_layer(visual,crop)
        view_tree = tree(view)
        world_points = mesh_layer(physical,crop)[0]
        for i,j in points:
            for ni,nj in ((i+1,j),(i,j+1)):
                for k,za in enumerate(candidates[i,j]):
                    for nk,zb in enumerate(candidates.get((ni,nj),())):
                        if abs(za-zb)>.24:
                            continue
                        xy = origin+np.linspace((i,j),(ni,nj),math.ceil(step/.08)+1)*step
                        result,reason = inspect_route(xy,(za+zb)/2,world,nav,robot,
                                                       nav_delta_limit=nav_delta_limit)
                        if result is None:
                            rejected[reason]+=1
                            continue
                        xyz,boxes,_ = result
                        if max(abs(xyz[0,2]-za),abs(xyz[-1,2]-zb))>.15:
                            rejected["wrong_level"]+=1
                            continue
                        lo,hi = np.min([box[0] for box in boxes],axis=0),np.max([box[1] for box in boxes],axis=0)
                        vp = view[0][((view[0]>=lo)&(view[0]<=hi)).all(axis=1)]
                        wp = world_points[((world_points>=lo)&(world_points<=hi)).all(axis=1)]
                        if any(intersects_slab(view_tree,vp,box) or
                               any(intersects_slab(bvh,pts,box) for bvh,pts in entities) or
                               np.any(((wp>=box[0])&(wp<=box[1])).all(axis=1)) for box in boxes):
                            rejected["visible_or_contained_obstacle"]+=1
                            continue
                        ids = [f"{i},{j},{k}",f"{ni},{nj},{nk}"]
                        for ident,p in zip(ids,xyz[[0,-1]]):
                            if ident in positions and np.linalg.norm(np.asarray(positions[ident])-p)>.025:
                                break
                        else:
                            positions.update(zip(ids,xyz[[0,-1]].tolist()))
                            edges.append({"ends":ids,"xyz":xyz.tolist()})
        print("tile",tile,"verified",len(edges),flush=True)
    return {"vertices":positions,"edges":edges,"candidate_columns":len(candidates),
            "rejected":dict(rejected),"step_m":step,"origin_xy_m":origin.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/scenarios/dust2-global-study.json")
    parser.add_argument("--output",type=Path,default=ROOT/".lab/dust2/global-audit.json")
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
    spec = json.loads(args.config.read_text())
    assets = ROOT.parent/"assets/dust2"
    if Path(bpy.data.filepath).resolve()!=assets/"dust2_layers.blend":
        raise ValueError("Откройте оригинальную сцену")
    report, groups, _, _, props = audit_assets(assets)
    visual = [o for o in bpy.data.collections["VISUAL"].objects if o.type=="MESH"]
    physical, _ = classify(bpy.data.collections["COLLISION"].objects,groups)
    transform = np.eye(4)
    transform[:3,:3] = GLTF_TO_WORLD @ SOURCE_TO_GLTF @ GLTF_TO_WORLD.T
    for obj in physical:
        if np.allclose(obj.matrix_world,np.eye(4),atol=1e-6):
            obj.matrix_world = Matrix(transform)
        elif not np.allclose(obj.matrix_world,transform,atol=1e-6):
            raise ValueError(f"Неизвестная матрица {obj.name}")
    robot = json.loads((ROOT/"configs/scenarios/dust2-original-extended.json").read_text())["robot"]
    grid = audit(bpy.context.scene,visual,physical,list(bpy.data.collections["NAVIGATION"].objects),
                 props,robot,spec["audit_step_m"],np.array(spec["audit_origin_xy_m"]),spec["nav_delta_limit_m"])
    write_json(args.output,{**grid,"robot":robot,"nav_delta_limit_m":spec["nav_delta_limit_m"],"scene_sha256":report["sha256"]["dust2_layers.blend"]})


if __name__=="__main__":
    main()
