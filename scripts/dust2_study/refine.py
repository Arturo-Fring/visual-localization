"""Локальное уточнение сертификации проездов по неизменным порогам."""
from collections import Counter, defaultdict
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix
from mathutils.bvhtree import BVHTree

sys.path.insert(0,str(Path(__file__).resolve().parent))
from paths import BASE, CODE, DATA, HERE, LAB
from lab_dust2_assets import GLTF_TO_WORLD, SOURCE_TO_GLTF, audit_assets
from lab_dust2_geometry import BOX_FACES, DOWN, classify, mesh_layer, tree
from lab_audit_dust2_global import sample_grid
from uirs.research.lab import write_json
from model import axes, footprint, limits, plane, rose

MODES=(
    ("coarse",.65,False,False,False),
    ("fine",.325,False,False,False),
    ("diagonal",.325,True,False,False),
    ("supplement",.325,True,True,False),
    ("yaw",.325,True,True,True),
)


def read(path):
    """Загрузить эталонный JSON."""
    return json.loads(path.read_text())


def inside(p,window):
    """Проверить мировые границы окна."""
    lo,hi=np.asarray(window["xy"])
    zlo,zhi=window["z"]
    return bool(np.all(lo<=p[:2]) and np.all(p[:2]<=hi) and zlo<=p[2]<=zhi)


def local_candidates(layer,world,window,step,origin,extra):
    """Сохранить слои NavMesh и локально дополнить площадки по физической опоре."""
    points=sample_grid(layer,step,origin)
    grid={}
    for (i,j),levels in points.items():
        xy=origin+step*np.array([i,j])
        for z in levels:
            p=np.r_[xy,z]
            if inside(p,window):
                grid.setdefault((i,j),[]).append((float(z),"nav"))
    if not extra:
        return grid
    nav_grid={key:value.copy() for key,value in grid.items()}
    for (i,j),levels in nav_grid.items():
        for di,dj in ((1,0),(-1,0),(0,1),(0,-1)):
            key=i+di,j+dj
            xy=origin+step*np.array(key)
            for z,_ in levels:
                hit,_,_,_=world.ray_cast((*xy,z+.22),DOWN,.46)
                if hit is None or not inside(np.asarray(hit),window):
                    continue
                candidates=grid.setdefault(key,[])
                if abs(hit.z-z)<=.22 and all(abs(hit.z-old)>.22 for old,_ in candidates):
                    candidates.append((float(hit.z),"physical"))
    return grid


def pose(xy,z,offsets,world,robot,tolerance):
    """Проверить девять лучей, плоскость и уровень в центре."""
    support=[]
    for dx,dy in offsets:
        hit,normal,_,_=world.ray_cast((xy[0]+dx,xy[1]+dy,z+.22),DOWN,max(.45,.22+tolerance+.04))
        if hit is None:
            return None,"support_missing",{"probe_xyz":[xy[0]+dx,xy[1]+dy,z]}
        tilt=math.degrees(math.acos(min(1.,abs(normal.z))))
        if tilt>robot["slope_deg"]:
            return None,"surface_slope",{"slope_deg":tilt,"probe_xyz":list(hit)}
        support.append(hit.z)
    angle,rough,center=plane(offsets,np.asarray(support))
    info={"slope_deg":angle,"roughness_m":rough,"physical_z_m":support[4],
          "guide_delta_m":abs(support[4]-z),"guide_z_m":z}
    reason=limits(angle,rough,robot["slope_deg"],robot["max_floor_residual_m"])
    if reason is None and info["guide_delta_m"]>tolerance:
        reason="guide_height"
    if reason is not None:
        return None,reason,info
    return (np.r_[xy,support[4]],max(support)),None,info


def swept(a,b,basis,half,robot,meshes):
    """Проверить огибающий объём в базисе фиксированного yaw."""
    xy=np.array([a[0][:2],b[0][:2]])@basis
    lo=np.r_[xy.min(axis=0)-half,min(a[1],b[1])+robot["floor_clearance_m"]]
    hi=np.r_[xy.max(axis=0)+half,max(a[1],b[1])+robot["body_height_m"]]
    corners=np.array([(x,y,z) for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])
    corners[:,:2]=corners[:,:2]@basis.T
    volume=BVHTree.FromPolygons(corners.tolist(),BOX_FACES)
    lower,upper=corners.min(axis=0),corners.max(axis=0)
    for reason,bvh,points in meshes:
        if bvh.overlap(volume):
            return reason
        subset=points[((points>=lower)&(points<=upper)).all(axis=1)]
        if len(subset):
            local=np.column_stack((subset[:,:2]@basis,subset[:,2]))
            if ((local>=lo)&(local<=hi)).all(axis=1).any():
                return reason
    return None


def check_edge(a,b,nav,world,meshes,robot,tol,yaw):
    """Вернуть ломаную проверенного перемещения и точку первого отказа."""
    half=robot["footprint_radius_m"]+robot["tracking_margin_m"]
    offset=footprint(half,yaw)
    basis=axes(yaw)
    count=max(1,math.ceil(np.linalg.norm(a[:2]-b[:2])/.08))
    pad=np.array([math.sqrt(2)*half+.02,math.sqrt(2)*half+.02,1.3])
    lo,hi=np.minimum(a,b)-pad,np.maximum(a,b)+pad
    nearby=[(reason,bvh,points[((points>=lo)&(points<=hi)).all(axis=1)])
            for reason,bvh,points in meshes]
    accepted=[]
    for p in np.linspace(a,b,count+1):
        guide=p[2]
        if nav is not None:
            hit,_,_,_=nav.ray_cast(p+[0,0,.45],DOWN,.9)
            if hit is None or abs(hit.z-p[2])>.24:
                return None,"nav_gap",p,{}
            guide=hit.z
        result,reason,info=pose(p[:2],guide,offset,world,robot,tol)
        if reason is not None:
            return None,reason,p,info
        if accepted:
            prev=accepted[-1]
            ds=np.linalg.norm(result[0][:2]-prev[0][:2])
            dz=abs(result[0][2]-prev[0][2])
            if dz>math.tan(math.radians(robot["slope_deg"]))*ds+.012:
                return None,"step",p,{"dz_m":float(dz),"ds_m":float(ds)}
            reason=swept(prev,result,basis,half,robot,nearby)
            if reason:
                return None,reason,p,info
        accepted.append(result)
    xyz=np.array([r[0] for r in accepted])
    if max(abs(xyz[0,2]-a[2]),abs(xyz[-1,2]-b[2]))>.15:
        return None,"wrong_level",a,{"start_delta_m":abs(xyz[0,2]-a[2]),"end_delta_m":abs(xyz[-1,2]-b[2])}
    return xyz,None,None,{}


def components(vertices,edges):
    """Найти компоненты графа с сохранением изолированных допустимых поз."""
    adj={k:[] for k in vertices}
    for e in edges:
        a,b=e["ends"]
        adj[a].append(b)
        adj[b].append(a)
    out={}
    for k in adj:
        if k in out:
            continue
        queue=[k]
        out[k]=k
        for a in queue:
            for b in adj[a]:
                if b not in out:
                    out[b]=k
                    queue.append(b)
    return out


def evaluate(window,mode,nav_layer,nav,world,meshes,origin,robot,tol,cache):
    """Сравнить один набор факторов в одном окне."""
    name,step,diagonal,extra,oriented=mode
    grid=local_candidates(nav_layer,world,window,step,origin,extra)
    marker={}
    rejected=[]
    absent=[]
    for (i,j),levels in grid.items():
        xy=origin+step*np.array([i,j])
        for k,(z,source) in enumerate(levels):
            p=np.r_[xy,z]
            marker[i,j,k]=(p,source)
    lo,hi=np.asarray(window["xy"])
    low=np.ceil((lo-origin)/step).astype(int)
    high=np.floor((hi-origin)/step).astype(int)
    for i in range(low[0],high[0]+1):
        for j in range(low[1],high[1]+1):
            if (i,j) in grid:
                continue
            xy=origin+step*np.array([i,j])
            zlo,zhi=window["z"]
            hit,_,_,_=world.ray_cast((*xy,zhi+.05),DOWN,zhi-zlo+.05)
            if hit is not None:
                absent.append(list(hit))
    vertices={}
    point_info=[]
    fixed=footprint(robot["footprint_radius_m"]+robot["tracking_margin_m"],0)
    for key,(p,source) in marker.items():
        result,reason,info=pose(p[:2],p[2],fixed,world,robot,tol)
        point_info.append((reason,info))
        if result is None:
            rejected.append({"kind":"center","reason":reason,"xyz":p.tolist(),"detail":info})
        else:
            vertices[",".join(map(str,key))]=result[0].tolist()
    if oriented:
        vertices.clear()
    tile_points={}
    edges=[]
    for (i,j,k),(a,asrc) in marker.items():
        for di,dj in rose(diagonal):
            point=(i+di,j+dj)
            for nk in range(len(grid.get(point,()))):
                b,bsrc=marker[(*point,nk)]
                if abs(a[2]-b[2])>.24:
                    rejected.append({"kind":"edge","reason":"level_delta","xyz":((a+b)/2).tolist(),
                                     "detail":{"dz_m":abs(a[2]-b[2])}})
                    continue
                yaw=math.atan2(dj,di) if oriented else 0
                used_nav=nav if asrc==bsrc=="nav" else None
                edge_cache_key=(tuple(a),tuple(b),used_nav is not None,round(yaw,8))
                if edge_cache_key not in cache:
                    tile=tuple(np.floor(a/2).astype(int))
                    if tile not in tile_points:
                        center=np.asarray(tile)*2
                        lo,hi=center-[2,2,2],center+[4,4,4]
                        tile_points[tile]=[(reason,bvh,pts[((pts>=lo)&(pts<=hi)).all(axis=1)])
                                           for reason,bvh,pts in meshes]
                    cache[edge_cache_key]=check_edge(a,b,used_nav,world,tile_points[tile],robot,tol,yaw)
                xyz,reason,p,detail=cache[edge_cache_key]
                if reason:
                    rejected.append({"kind":"edge","reason":reason,"xyz":p.tolist(),"detail":detail,
                                     "ends_xyz":[a.tolist(),b.tolist()]})
                    continue
                keys=[f"{i},{j},{k}",f"{point[0]},{point[1]},{nk}"]
                mismatch=any(key in vertices and np.linalg.norm(np.asarray(vertices[key])-p)>.025
                             for key,p in zip(keys,xyz[[0,-1]]))
                if mismatch:
                    rejected.append({"kind":"edge","reason":"endpoint_mismatch","xyz":a.tolist(),"detail":{}})
                    continue
                vertices.update(zip(keys,xyz[[0,-1]].tolist()))
                edges.append({"ends":keys,"xyz":xyz.tolist(),"yaw_deg":math.degrees(yaw),
                              "source":[asrc,bsrc]})
    comp=components(vertices,edges) if not oriented else {}
    sensitivity={}
    measured=[info for _,info in point_info if "roughness_m" in info]
    for angle,rough in ((6.,.025),(8.,.025),(10.,.025),(8.,.020),(8.,.030)):
        sensitivity[f"{angle:g}deg_{rough:.3f}m"]=sum(
            limits(r["slope_deg"],r["roughness_m"],angle,rough) is None for r in measured
            if r["guide_delta_m"]<=tol)
    return {"id":name,"step":step,"vertices":vertices,"edges":edges,"rejected":rejected,
            "absence_with_surface":absent,"candidate_sources":dict(Counter(src for _,src in marker.values())),
            "components":sorted(Counter(comp.values()).values(),reverse=True),
            "center_plane_samples":len(measured),"center_plane_sensitivity":sensitivity}


def evaluate_anchors(run,anchors,window):
    """Сопоставить именованные точки с локальным графом без перехода между этажами."""
    if run["id"]=="yaw":
        return {}
    comp=components(run["vertices"],run["edges"])
    nodes=list(comp)
    coords=np.array(list(run["vertices"].values()))
    out={}
    for name,p in anchors.items():
        p=np.array(p)
        if not inside(p,window):
            out[name]={"status":"outside_window"}
        elif not nodes:
            out[name]={"status":"no_vertex"}
        else:
            d=np.linalg.norm(coords-p,axis=1)
            i=int(np.argmin(d))
            if d[i]<=.50 and abs(coords[i,2]-p[2])<=.15:
                out[name]={"status":"snapped","component":comp[nodes[i]],"vertex":nodes[i],
                           "offset_m":float(d[i])}
            else:
                out[name]={"status":"no_vertex","nearest_m":float(d[i])}
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows",type=Path,default=HERE/"windows.json")
    parser.add_argument("--only",nargs="+",help="Задать идентификаторы окон")
    parser.add_argument("--output",type=Path,default=DATA/"window-results.json")
    args=parser.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
    started=time.monotonic()
    root=LAB.parent/"assets/dust2"
    source,groups,_,_,props=audit_assets(root)
    if Path(bpy.data.filepath).resolve()!=root/"dust2_layers.blend":
        raise ValueError("Откройте исходную сцену")
    original=read(BASE/"grid-connected.json")
    if original["scene_sha256"]!=source["sha256"]["dust2_layers.blend"]:
        raise ValueError("Хеш сцены не совпал с исходным экспериментом")
    robot=original["robot"]
    assert robot["slope_deg"]==8 and robot["max_floor_residual_m"]==.025
    physical,_=classify(bpy.data.collections["COLLISION"].objects,groups)
    visual=[o for o in bpy.data.collections["VISUAL"].objects if o.type=="MESH"]
    transform=np.eye(4)
    transform[:3,:3]=GLTF_TO_WORLD@SOURCE_TO_GLTF@GLTF_TO_WORLD.T
    for obj in physical:
        if np.allclose(obj.matrix_world,np.eye(4),atol=1e-6):
            obj.matrix_world=Matrix(transform)
        elif not np.allclose(obj.matrix_world,transform,atol=1e-6):
            raise ValueError(obj.name)
    nav_layer=mesh_layer(list(bpy.data.collections["NAVIGATION"].objects))
    nav=tree(nav_layer)
    world=tree(mesh_layer(physical))
    origin=np.asarray(original["origin_xy_m"])
    tol=.22
    result=[]
    nav_xyz,nav_faces=nav_layer
    nav_triangles=nav_xyz[nav_faces]
    known=read(LAB/".lab/dust2/global-survey/simulation/survey.json")["nodes"]
    for window in read(args.windows):
        if args.only and window["id"] not in args.only:
            continue
        low,high=np.asarray(window["xy"])
        crop=np.array([[*(low-1.6),window["z"][0]-1.],[*(high+1.6),window["z"][1]+1.4]])
        phys=mesh_layer(physical,crop)
        vis=mesh_layer(visual,crop)
        meshes=[("physical_collision",tree(phys),phys[0]),("visual_collision",tree(vis),vis[0])]
        meshes.extend(("entity_collision",tree(part),part[0]) for part in props)
        prior=[e for e in original["edges"] if all(inside(np.array(p),window)
                for p in (e["xyz"][0],e["xyz"][-1]))]
        mask=((nav_triangles.min(axis=1)<=crop[1])&(nav_triangles.max(axis=1)>=crop[0])).all(axis=1)
        window_nav=(nav_xyz,nav_faces[mask])
        anchors={k:known[k]["xyz_m"] for k in window["anchors"]}
        runs=[]
        cache={}
        run_modes=MODES if "fine_step" not in window else (
            ("diagonal",.325,True,True,False),("micro",window["fine_step"],True,True,False))
        for mode in run_modes:
            run=evaluate(window,mode,window_nav,nav,world,meshes,origin,robot,tol,cache)
            run["anchors"]=evaluate_anchors(run,anchors,window)
            runs.append(run)
            print(window["id"],run["id"],run["candidate_sources"],"edges",len(run["edges"]),
                  dict(Counter(r["reason"] for r in run["rejected"])),flush=True)
        result.append({**window,"published_grid_edges":prior,"runs":runs})
        write_json(args.output,{"base_commit":"25f66bba74788b4425dac9ec0fefd95bceca1a1e",
                   "scene_sha256":original["scene_sha256"],"robot":robot,"guide_tolerance_m":tol,
                   "elapsed_s":time.monotonic()-started,"windows":result})


if __name__=="__main__":
    main()
