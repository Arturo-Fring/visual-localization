"""Static wheeled traversability on the original scene."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import os
sys.path.extend(os.environ.get("PYTHONPATH","").split(":"))
import refine as rf
from paths import BASE, LAB, OUT
from collections import Counter, defaultdict
from math import hypot, radians, cos, tan, ceil
from mathutils import Matrix
from mathutils.bvhtree import BVHTree
import bpy
import numpy as np

import json
BODY=json.loads((Path(__file__).resolve().parents[1]/"room/robot_profiles.json").read_text())["profiles"]["wheel"]
HALF=BODY["side"]/2+BODY["gap"]
SLOPE=BODY["slope"]
LIMIT=tan(radians(SLOPE))
STEP=.65
OFF=[(x,y) for x in (-HALF,0,HALF) for y in (-HALF,0,HALF)]
FIT=np.linalg.pinv([[x,y,1] for x,y in OFF])


def support(x,y,z,world,visible):
    hit=world.ray_cast((x,y,z+.30),rf.DOWN,.64)[0]
    if hit is None or abs(hit.z-z)>.30:
        return None,"guide"
    heights=[]
    for dx,dy in OFF:
        p,n,_,_=world.ray_cast((x+dx,y+dy,hit.z+.21),rf.DOWN,.42)
        if p is None:
            return None,"support"
        if abs(n.z)<cos(radians(SLOPE)):
            return None,"face"
        heights.append(p.z)
    a,b,c=FIT@heights
    if hypot(a,b)>LIMIT:
        return None,"slope"
    if max(abs(a*x0+b*y0+c-h) for (x0,y0),h in zip(OFF,heights))>BODY["step"]:
        return None,"rough"
    floor=visible.ray_cast((x,y,hit.z+.18),rf.DOWN,.36)[0]
    if floor is None or abs(floor.z-hit.z)>.115:
        return None,"visible_floor"
    return (x,y,hit.z,float(a),float(b),float(c),floor.z),None


def segment(a,b,trees):
    dx,dy=b[0]-a[0],b[1]-a[1]
    limit=LIMIT*hypot(dx,dy)+.009
    if abs(a[2]-b[2])>limit or abs(a[6]-b[6])>limit+.012:
        return "step"
    corners=[]
    for x in (min(a[0],b[0])-HALF,max(a[0],b[0])+HALF):
        for y in (min(a[1],b[1])-HALF,max(a[1],b[1])+HALF):
            floors=[p[5]+p[3]*(x-p[0])+p[4]*(y-p[1]) for p in (a,b)]
            corners.extend([(x,y,min(floors)+BODY["clearance"]),(x,y,max(floors)+BODY["height"])])
    body=BVHTree.FromPolygons(corners,rf.BOX_FACES)
    for reason,tree in trees:
        if tree.overlap(body):
            return reason
    return None


def scene_trees(source_graph=BASE/"grid-connected.json"):
    source,groups,_,_,props=rf.audit_assets(LAB.parent/"assets/dust2")
    old=rf.read(source_graph)
    assert old["scene_sha256"]==source["sha256"]["dust2_layers.blend"]
    physical,_=rf.classify(bpy.data.collections["COLLISION"].objects,groups)
    transform=np.eye(4)
    transform[:3,:3]=rf.GLTF_TO_WORLD@rf.SOURCE_TO_GLTF@rf.GLTF_TO_WORLD.T
    for obj in physical:
        if np.allclose(obj.matrix_world,np.eye(4),atol=1e-6):
            obj.matrix_world=Matrix(transform)
        elif not np.allclose(obj.matrix_world,transform,atol=1e-6):
            raise ValueError(obj.name)
    world=rf.tree(rf.mesh_layer(physical))
    visual=[o for o in bpy.data.collections["VISUAL"].objects if o.type=="MESH"]
    visible=rf.tree(rf.mesh_layer(visual))
    trees=[("physical",world),("visual",visible)]+[("entity",rf.tree(layer)) for layer in props]
    return world,visible,trees,old,source


def main():
    world,visible,trees,old,source=scene_trees()
    nav=rf.mesh_layer(list(bpy.data.collections["NAVIGATION"].objects))
    origin=np.array(old["origin_xy_m"])
    grid=rf.sample_grid(nav,STEP,origin)
    print("columns",len(grid),flush=True)
    candidates=defaultdict(list)
    rejected=[]
    for (i,j),levels in grid.items():
        x,y=origin+STEP*np.array([i,j])
        for k,z in enumerate(levels):
            p,reason=support(float(x),float(y),z,world,visible)
            if reason:
                rejected.append([reason,x,y,z])
            elif all(abs(q[2]-p[2])>.08 for _,q in candidates[i,j]):
                candidates[i,j].append((f"{i},{j},{k}",p))
    vertices={}
    edges=[]
    for idx,((i,j),starts) in enumerate(candidates.items()):
        for di,dj in rf.rose(True):
            for u,a in starts:
                for v,b in candidates.get((i+di,j+dj),[]):
                    distance=hypot(di,dj)*STEP
                    if abs(a[2]-b[2])>LIMIT*distance+.02:
                        continue
                    count=ceil(distance/.075)
                    path=[a[:3]]
                    prev=a
                    for t in range(1,count+1):
                        guide=[a[k]+(b[k]-a[k])*t/count for k in range(3)]
                        p,reason=(b,None) if t==count else support(*guide,world,visible)
                        reason=reason or segment(prev,p,trees)
                        if reason:
                            rejected.append([reason,*guide])
                            break
                        path.append(p[:3])
                        prev=p
                    else:
                        vertices[u],vertices[v]=a[:3],b[:3]
                        edges.append(dict(ends=[u,v],xyz=path))
        if idx%2000==0:
            print(idx,len(edges),flush=True)
    print(Counter(r[0] for r in rejected),flush=True)
    rf.write_json(OUT/"wheel.json",dict(vertices=vertices,edges=edges,rejected=rejected,scene_sha256=old["scene_sha256"]))


if __name__=="__main__":
    main()
