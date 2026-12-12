"""Локализовать причины отказа у коротких физических перемычек Dust II."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Matrix

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lab_verify_dust2_connectors import ROOT, candidates
from lab_dust2_assets import GLTF_TO_WORLD, SOURCE_TO_GLTF, audit_assets
from lab_dust2_geometry import DOWN, classify, inspect_route, intersects_slab, mesh_layer, tree
from uirs.research.lab import write_json
from lab_dust2_global_graph import certified_graph


def main():
    """Проверить до восьми коротких вариантов на группу и сохранить профили."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--centers-only",action="store_true")
    args=parser.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
    folder = ROOT/".lab/dust2"
    audit = json.loads((folder/"global-audit-connected.json").read_text())
    root = ROOT.parent/"assets/dust2"
    source,groups,_,_,props = audit_assets(root)
    if Path(bpy.data.filepath).resolve()!=root/"dust2_layers.blend" or source["sha256"]["dust2_layers.blend"]!=audit["scene_sha256"]:
        raise ValueError("Аудит и сцена расходятся")
    physical,_ = classify(bpy.data.collections["COLLISION"].objects,groups)
    visual = [o for o in bpy.data.collections["VISUAL"].objects if o.type=="MESH"]
    transform = np.eye(4)
    transform[:3,:3] = GLTF_TO_WORLD@SOURCE_TO_GLTF@GLTF_TO_WORLD.T
    for obj in physical:
        if np.allclose(obj.matrix_world,np.eye(4),atol=1e-6):
            obj.matrix_world = Matrix(transform)
        elif not np.allclose(obj.matrix_world,transform,atol=1e-6):
            raise ValueError(obj.name)
    world = tree(mesh_layer(physical))
    entities = [(tree(layer),layer[0]) for layer in props]
    if args.centers_only:
        spec=json.loads((ROOT/"configs/scenarios/dust2-global-study.json").read_text())
        nodes,_,_=certified_graph(audit,spec)
        center_checks={}
        for ident,node in nodes.items():
            p=np.asarray(node["xyz_m"])
            status={}
            result,_=inspect_route(np.stack((p[:2],p[:2])),[p[2],p[2]],world,None,
                                   audit["robot"],probe=status)
            if result is not None:
                xyz,boxes,stats=result
                crop=np.array([p-[1,1,.4],p+[1,1,1.1]])
                vm=mesh_layer(visual,crop)
                vt=tree(vm)
                physical_points=mesh_layer(physical,crop)[0]
                hit=vt.ray_cast(p+[0,0,.24],DOWN,.44)[0]
                if abs(xyz[0,2]-p[2])>.025:
                    status={"reason":"endpoint_mismatch"}
                elif hit is None or abs(hit.z-p[2])>.10:
                    status={"reason":"visual_floor_disagreement"}
                elif any(intersects_slab(vt,vm[0],box) or
                         any(intersects_slab(bvh,pts,box) for bvh,pts in entities) or
                         np.any(((physical_points>=box[0])&(physical_points<=box[1])).all(axis=1))
                         for box in boxes):
                    status={"reason":"stationary_overlap"}
                else:
                    status={"reason":"passed",**stats[0],"collision_floor_z_m":float(xyz[0,2]),
                            "visual_floor_z_m":hit.z}
            center_checks[ident]=status
        write_json(folder/"global-center-checks.json",center_checks)
        print(Counter(r["reason"] for r in center_checks.values()),flush=True)
        return
    positions, proposals = candidates(audit,3.)
    rows = []
    for group,options in enumerate(proposals):
        for d,a,b in options[:8]:
            expected = np.linspace(positions[a],positions[b],math.ceil(d/.08)+1)
            probe = {}
            result,_ = inspect_route(expected[:,:2],expected[:,2],world,None,audit["robot"],probe=probe)
            profile = []
            for p in expected:
                hit,normal,_,_ = world.ray_cast(p+[0,0,.4],DOWN,1.2)
                profile.append(None if hit is None else [hit.z,
                               math.degrees(math.acos(min(1.,abs(normal.z))))])
            measured_path = None
            if result is not None:
                xyz,boxes,_ = result
                if max(np.linalg.norm(xyz[0]-positions[a]),np.linalg.norm(xyz[-1]-positions[b]))>.025:
                    probe = {"reason":"endpoint_mismatch","xyz":xyz[-1].tolist()}
                else:
                    crop = np.array([xyz.min(axis=0)-[1,1,.4],xyz.max(axis=0)+[1,1,1.1]])
                    view = mesh_layer(visual,crop)
                    visual_tree = tree(view)
                    phys = mesh_layer(physical,crop)[0]
                    blockers = [("visual_intersection",visual_tree,view[0]),
                                *((f"entity_intersection_{i}",bvh,pts) for i,(bvh,pts) in enumerate(entities))]
                    for p in xyz:
                        hit = visual_tree.ray_cast(p+[0,0,.24],DOWN,.44)[0]
                        if hit is None or abs(hit.z-p[2])>.10:
                            probe = {"reason":"visual_floor_disagreement","xyz":p.tolist(),
                                     "visible_z_m":None if hit is None else hit.z}
                            break
                    if not probe:
                        for lo,hi in boxes:
                            reason = next((name for name,bvh,pts in blockers
                                           if intersects_slab(bvh,pts,(lo,hi))),None)
                            if reason is None and np.any(((phys>=lo)&(phys<=hi)).all(axis=1)):
                                reason = "contained_physical_obstacle"
                            if reason is not None:
                                probe = {"reason":reason,"xyz":((lo+hi)/2).tolist(),
                                         "bounds_m":[lo.tolist(),hi.tolist()]}
                                break
                    if not probe:
                        probe = {"reason":"candidate_passed","xyz":xyz[len(xyz)//2].tolist()}
                        measured_path = xyz.tolist()
            rows.append({"group":group,"ends":[a,b],"length_m":d,"chord_xyz":expected.tolist(),
                         "profile_z_and_slope":profile,"checked_path":measured_path,**probe})
    counts = dict(Counter(row["reason"] for row in rows))
    write_json(folder/"global-gap-diagnostics.json",{"groups":len(proposals),"counts":counts,"rows":rows})
    print(counts,flush=True)


if __name__=="__main__":
    main()
