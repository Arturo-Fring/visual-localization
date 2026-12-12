"""Длинные проезды по проверенным переходам в окрестности пилота."""
import math
from collections import defaultdict, deque

import numpy as np

from lab_dust2_geometry import inspect_route, intersects_slab, mesh_layer, tree


def plan_extended(visual, physical, world, nav, entities, config):
    """Проверить решётку и выбрать два независимых проезда с возвратом."""
    spec = config["extended"]
    origin = np.asarray(spec["origin"])
    stride = .65
    radius = 20
    crop = np.array([origin - (15, 15, 1.5), origin + (15, 15, 2)])
    vis = mesh_layer(visual, crop)
    phys = mesh_layer(physical, crop)
    obstacles = [(tree(layer), layer[0]) for layer in (vis, *entities)]
    graph = defaultdict(list)
    positions = {}
    diagnostics = {}
    for i in range(-radius, radius+1):
        for j in range(-radius, radius+1):
            a = (i,j)
            for b in ((i+1,j),(i,j+1)):
                xy = origin[:2] + np.linspace(a,b,10)*stride
                checked, _ = inspect_route(xy, origin[2], world, nav, config["robot"])
                if checked is None:
                    continue
                xyz, boxes, checks = checked
                if any(intersects_slab(bvh, vertices, box) for bvh,vertices in obstacles for box in boxes):
                    continue
                if any(((phys[0]>=lo)&(phys[0]<=hi)).all(axis=1).any() for lo,hi in boxes):
                    continue
                graph[a].append(b)
                graph[b].append(a)
                positions[a],positions[b]=xyz[0],xyz[-1]
                diagnostics[a],diagnostics[b]=checks[0],checks[-1]
    if not graph:
        raise ValueError("Нет проверенных переходов")
    start = min(graph,key=lambda p: sum(v*v for v in p))

    def search(root):
        parents={root:None}
        distance={root:0}
        queue=deque([root])
        while queue:
            a=queue.popleft()
            for b in graph[a]:
                if b not in parents:
                    parents[b]=a
                    distance[b]=distance[a]+1
                    queue.append(b)
        return parents,distance

    def path(a,b):
        parents,_=search(a)
        result=[b]
        while result[-1]!=a:
            result.append(parents[result[-1]])
        return result[::-1]

    _, distances=search(start)
    print("EXTENDED component",len(distances),"diameter from seed",max(distances.values()),flush=True)
    far=max(distances,key=distances.get)
    axis=path(start,far)
    if len(axis)<24:
        raise ValueError(f"Недостаточная длина связной области: {len(axis)}")
    a,b=axis[1],axis[min(33,len(axis)-2)]
    mid=axis[len(axis)//2]
    base=path(a,b)
    # Отдельные точки разворота, чтобы query не был обращённой копией reference.
    _, da=search(a)
    _, db=search(b)
    def flank(node, other, distances):
        choices=[p for p in distances if 2<=distances[p]<=5 and p not in base]
        return min(choices,key=lambda p: abs(distances[p]-4)+.2*sum(abs(x-y) for x,y in zip(p,other))) if choices else node
    qa,qb=flank(a,b,da),flank(b,a,db)
    if qa==a and qb==b:
        qa,qb=base[3],base[-3]
    paths={"reference":base+path(b,mid)[1:], "query":path(qb,qa)+path(qa,qb)[1:]}
    routes={}
    for role, route in paths.items():
        xyz=np.asarray([positions[p] for p in route])
        frames=[]
        previous=None
        def add(p, angle, diag):
            frames.append({"xyz_rpy":[p[0],p[1],p[2]+config["robot"]["camera_height_m"],
                                     0., math.radians(4),angle], **diag})
        for i,(p,q) in enumerate(zip(xyz,xyz[1:])):
            yaw=math.atan2(q[1]-p[1],q[0]-p[0])
            if previous is not None:
                delta=math.atan2(math.sin(yaw-previous),math.cos(yaw-previous))
                for part in np.linspace(0,1,math.ceil(abs(delta)/.60)+1)[1:]:
                    add(p,previous+part*delta,diagnostics[route[i]])
            add(p+(q-p)*(.39 if role=="reference" else .62),yaw,diagnostics[route[i]])
            previous=yaw
        add(xyz[-1],previous,diagnostics[route[-1]])
        length=float(np.linalg.norm(np.diff(xyz,axis=0),axis=1).sum())
        routes[role]={"frames":frames,"floor_xyz_m":xyz.tolist(),"length_m":length,
                      "swept_segments":9*(len(xyz)-1)}
        print(role,length,len(frames),flush=True)
    selection = {"checked_component_nodes":len(distances),"grid_step_m":stride}
    if spec.get("export_verified_grid"):
        selection["verified_grid"] = {
            "vertices": {f"{i},{j}": positions[i,j].tolist() for i,j in distances},
            "edges": [[f"{a[0]},{a[1]}",f"{b[0]},{b[1]}"]
                      for a in distances for b in graph[a] if a<b],
        }
    return routes,selection
