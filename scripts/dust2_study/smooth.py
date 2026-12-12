"""Сглаживание и повторная проверка движения на геометрии Blender."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import refine as rf
from paths import OUT, BASE, LAB
import bpy
import numpy as np
from mathutils import Matrix


def length(path):
    return float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum())


def check(points,world,meshes,robot):
    offsets=rf.footprint(robot["footprint_radius_m"]+robot["tracking_margin_m"],0)
    previous=None
    xyz=[]
    for i,p in enumerate(points):
        pose,reason,info=rf.pose(p[:2],p[2],offsets,world,robot,.22)
        if reason or info["guide_delta_m"]>.15:
            return None,i,reason or "wrong_level"
        if previous:
            ds=np.linalg.norm(p[:2]-previous[0][:2])
            if ds>.080001 or abs(pose[0][2]-previous[0][2])>np.tan(np.radians(8))*ds+.012:
                return None,i,"step"
            reason=rf.swept(previous,pose,np.eye(2),offsets[-1,0],robot,meshes)
            if reason:
                return None,i,reason
        previous=pose
        xyz.append(pose[0])
    return np.array(xyz),None,None


def main():
    source,groups,_,_,props=rf.audit_assets(LAB.parent/"assets/dust2")
    old=rf.read(BASE/"grid-connected.json")
    assert old["scene_sha256"]==source["sha256"]["dust2_layers.blend"]
    physical,_=rf.classify(bpy.data.collections["COLLISION"].objects,groups)
    transform=np.eye(4)
    transform[:3,:3]=rf.GLTF_TO_WORLD@rf.SOURCE_TO_GLTF@rf.GLTF_TO_WORLD.T
    for obj in physical:
        if np.allclose(obj.matrix_world,np.eye(4),atol=1e-6):
            obj.matrix_world=Matrix(transform)
        elif not np.allclose(obj.matrix_world,transform,atol=1e-6):
            raise ValueError(obj.name)
    visual=[o for o in bpy.data.collections["VISUAL"].objects if o.type=="MESH"]
    world=rf.tree(rf.mesh_layer(physical))
    routes=[]
    for row in rf.read(OUT/"planned.json"):
        raw=np.asarray(row["xyz"])
        crop=np.array([raw.min(0)-1.5,raw.max(0)+1.5])
        meshes=[]
        for name,layer in [("physical",rf.mesh_layer(physical,crop)),("visual",rf.mesh_layer(visual,crop)),
                           *(("entity",part) for part in props)]:
            # Индекс вершин для теста полного вложения.
            meshes.append((name,rf.tree(layer),layer[0]))
        for width in (9,5,3):
            pad=width//2
            candidate=raw.copy()
            candidate[pad:-pad]=np.array([raw[j:j+len(raw)-2*pad] for j in range(width)]).mean(0)
            # Уплотняем только профиль пробы вдоль траектории.
            points=[candidate[0]]
            for a,b in zip(candidate,candidate[1:]):
                n=max(1,int(np.ceil(np.linalg.norm(a[:2]-b[:2])/.08)))
                points.extend(np.linspace(a,b,n+1)[1:])
            path,i,reason=check(points,world,meshes,old["robot"])
            if path is not None:
                routes.append(dict(**row,smooth=path.tolist(),width=width,length=length(path),raw_length=length(raw)))
                print("OK",len(routes),width,length(path),flush=True)
                break
            print("reject",width,i,reason,flush=True)
        rf.write_json(OUT/"routes.json",routes)
    if len(routes)<3:
        raise ValueError("Недостаточно проверенных маршрутов")


if __name__=="__main__":
    main()
