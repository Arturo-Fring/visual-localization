"""Два геометрических профиля Dust II и проверка указанных коридоров."""
import json
from pathlib import Path
import sys
import argparse


import bpy
import numpy as np
from mathutils import Matrix

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
OUTPUT = LAB / ".lab/dust2/routes"
sys.path[:0] = [str(HERE),str(LAB/"scripts"),str(LAB)]
from planner import Network
from lab_audit_dust2_global import audit
from lab_dust2_assets import GLTF_TO_WORLD, SOURCE_TO_GLTF, audit_assets
from lab_dust2_geometry import DOWN, bounds, classify, inspect_route, intersects_slab, mesh_layer, tree
from uirs.research.lab import write_json


def read(path):
    """Загрузить сохранённые параметры."""
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE/"routes.json")
    parser.add_argument("--grid-only", action="store_true")
    parser.add_argument("--connected", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
    spec = read(args.config)
    root = LAB.parent/"assets/dust2"
    source,groups,_,_,props = audit_assets(root)
    if Path(bpy.data.filepath).resolve()!=root/"dust2_layers.blend":
        raise ValueError("Нужна исходная сцена")
    original = read(LAB/".lab/dust2/global-audit-connected.json")
    if original["scene_sha256"] != source["sha256"]["dust2_layers.blend"]:
        raise ValueError("Сцена и контрольный аудит различаются")
    physical,_ = classify(bpy.data.collections["COLLISION"].objects,groups)
    visual = [o for o in bpy.data.collections["VISUAL"].objects if o.type=="MESH"]
    nav = list(bpy.data.collections["NAVIGATION"].objects)
    transform = np.eye(4)
    transform[:3,:3] = GLTF_TO_WORLD@SOURCE_TO_GLTF@GLTF_TO_WORLD.T
    for obj in physical:
        if np.allclose(obj.matrix_world,np.eye(4),atol=1e-6):
            obj.matrix_world = Matrix(transform)
        elif not np.allclose(obj.matrix_world,transform,atol=1e-6):
            raise ValueError(obj.name)
    evidence=LAB/".lab/maps/house-physical-v2"
    measurements=[read(evidence/f) for f in ("robot-footprint.json","validation-footprint.json","query-footprint.json")]
    radius=max(r["max_collision_radius_m"] for r in measurements)
    if spec["footprint_radius_m"]<radius:
        raise ValueError(f"Габарит меньше измеренного радиуса {radius:.6f} м")
    robot = {**original["robot"],"footprint_radius_m":spec["footprint_radius_m"]}
    output = OUTPUT/"grid.json"
    if output.exists():
        grid = read(output)
        if grid["robot"] != robot or grid["scene_sha256"] != original["scene_sha256"]:
            raise ValueError("Артефакт решётки относится к другому профилю")
    else:
        grid = audit(bpy.context.scene,visual,physical,nav,props,robot,original["step_m"],
                     np.array(original["origin_xy_m"]),original["nav_delta_limit_m"])
        grid.update(robot=robot,scene_sha256=original["scene_sha256"])
        write_json(output,grid)
    if args.grid_only:
        return
    if args.connected:
        grid = read(OUTPUT/"grid-connected.json")
        if grid["robot"] != robot or grid["scene_sha256"] != original["scene_sha256"]:
            raise ValueError("Перемычки относятся к другой решётке")
    network = Network(grid)
    world = tree(mesh_layer(physical))
    entities = [(tree(layer),layer[0]) for layer in props]
    nodes = read(LAB/".lab/dust2/global-survey/simulation/survey.json")["nodes"]
    doors = [(obj.name,bounds(obj)) for obj in visual if "door" in obj.name.lower()]
    rows = []
    for case in [*spec["cases"],*spec["routes"]]:
        points = [np.asarray(nodes[v]["xyz_m"] if isinstance(v,str) else v) for v in case["via"]]
        segments = [(a,b,"направляющая") for a,b in zip(points,points[1:])]
        for a,b in zip(points,points[1:]):
            ka,kb = (network.snap(p,spec["snap_m"]) for p in (a,b))
            if ka is None or kb is None:
                continue
            first,_ = network.search(ka)
            if kb in first:
                continue
            other,_ = network.search(kb)
            pa = np.array([network.positions[k] for k in first])
            pb = np.array([network.positions[k] for k in other])
            distance = np.linalg.norm(pa[:,None,:2]-pb[None,:,:2],axis=2)
            heights = abs(pa[:,None,2]-pb[None,:,2])
            i,j = np.unravel_index((distance+2*heights).argmin(),distance.shape)
            segments.append((pa[i],pb[j],"края компонент"))
        for a,b,source in segments:
            d = np.linalg.norm((a-b)[:2])
            expected = np.linspace(a,b,max(2,int(np.ceil(d/.08))+1))
            status = {}
            guide = expected[:,2].copy()
            if source == "края компонент":
                level = a[2]
                for i,p in enumerate(expected[1:],1):
                    hit,_,_,_ = world.ray_cast((p[0],p[1],level+.22),DOWN,.47)
                    if hit is None:
                        break
                    level = hit.z
                    guide[i] = level
            result,_ = inspect_route(expected[:,:2],guide,world,None,robot,probe=status)
            profile = []
            for p in expected:
                hit,normal,_,_ = world.ray_cast(p+[0,0,.4],DOWN,1.2)
                profile.append(None if hit is None else hit.z)
            if result is not None:
                xyz,boxes,_ = result
                if max(np.linalg.norm(xyz[0]-a),np.linalg.norm(xyz[-1]-b))>.025:
                    status = {"reason":"endpoint_mismatch","xyz":xyz[-1].tolist()}
                else:
                    crop = np.array([xyz.min(axis=0)-[1,1,.4],xyz.max(axis=0)+[1,1,1.1]])
                    view = mesh_layer(visual,crop)
                    visual_tree = tree(view)
                    phys = mesh_layer(physical,crop)[0]
                    blockers = [("visual_intersection",visual_tree,view[0]),
                                *((f"entity_intersection_{i}",t,p) for i,(t,p) in enumerate(entities))]
                    for p in xyz:
                        hit = visual_tree.ray_cast(p+[0,0,.24],DOWN,.44)[0]
                        if hit is None or abs(hit.z-p[2])>.10:
                            status = {"reason":"visual_floor_disagreement","xyz":p.tolist()}
                            break
                    if not status:
                        for lo,hi in boxes:
                            reason = next((name for name,t,p in blockers if intersects_slab(t,p,(lo,hi))),None)
                            if reason is None and np.any(((phys>=lo)&(phys<=hi)).all(axis=1)):
                                reason = "contained_physical_obstacle"
                            if reason:
                                status = {"reason":reason,"xyz":((lo+hi)/2).tolist(),
                                          "bounds_m":[lo.tolist(),hi.tolist()]}
                                break
                    if not status:
                        status = {"reason":"passed","xyz":xyz[len(xyz)//2].tolist(),"path":xyz.tolist()}
            pos = np.asarray(status["xyz"])
            around = np.array([pos-[1.4,1.4,1.1],pos+[1.4,1.4,1.4]])
            local = {}
            for name,objects in (("visible",visual),("collision",physical)):
                try:
                    v,f = mesh_layer(objects,around)
                except ValueError:
                    continue
                local[name] = {"vertices":v.tolist(),"faces":f.tolist()}
            nearby_doors = [name for name,box in doors if np.all(box[0]<=around[1]) and np.all(box[1]>=around[0])]
            rows.append({"id":case["id"],"nearby_door_meshes":nearby_doors,"source":source,"chord":expected.tolist(),"profile_z":profile,
                         "local_mesh":local,**status})
    write_json(OUTPUT/"diagnostics.json",rows)


if __name__=="__main__":
    main()
