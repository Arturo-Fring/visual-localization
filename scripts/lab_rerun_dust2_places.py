"""Сравнение локальных RGB-D представлений Dust II в существующем Rerun."""
import argparse
from colorsys import hsv_to_rgb
from collections import defaultdict, deque
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image
import rerun as rr
import rerun.blueprint as bp

from lab_rerun_dust2_topology import (ROOT, PALETTE, GLTF_TO_WORLD, covered, eye, graph,
                                    log_camera, observations, read, spatial)
from uirs.research.lab import write_json
from uirs.research.rgbd import backproject_pixels

NAMES = {"A":"1 × 12","B":"3 × 4","C":"6 × 2","D":"12 · проезд"}
EDGE_NAMES = {"sequence":"Порядок","near":"Близость","visible":"Общая видимость"}


def alternative(floor, indices, grid):
    """Найти обход по подтверждённым рёбрам, не используя середину основной трассы."""
    vertices = {k:np.asarray(p) for k,p in grid["vertices"].items()}
    keys = [min(vertices,key=lambda k:np.linalg.norm(vertices[k]-p)) for p in floor]
    if max(np.linalg.norm(vertices[k]-p) for k,p in zip(keys,floor))>.015:
        raise ValueError("Проверенная решётка и исходный маршрут разошлись")
    adjacency = defaultdict(list)
    for a,b in grid["edges"]:
        adjacency[a].append(b)
        adjacency[b].append(a)
    alternatives = []
    anchors = [keys[i] for i in indices]
    for i,j in combinations(range(len(anchors)),2):
        a,b = anchors[i],anchors[j]
        blocked = set(keys)-{a,b}
        parent = {a:None}
        queue = deque([a])
        while queue and b not in parent:
            u = queue.popleft()
            for v in adjacency[u]:
                if v not in blocked and v not in parent and not (u==a and v==b):
                    parent[v] = u
                    queue.append(v)
        if b in parent:
            path = [b]
            while path[-1]!=a:
                path.append(parent[path[-1]])
            if len(path)>2:
                alternatives.append((len(path),i,j,path[::-1]))
    if not alternatives:
        return None
    _,i,j,path = min(alternatives)
    return i,j,np.array([vertices[k] for k in path])


def log_map(topology, study, floor, grid):
    """Записать глобальные узлы, области и подтверждённые переходы."""
    nodes = topology["nodes"]
    indices = [n["waypoint"] for n in nodes]
    ids = [n["id"] for n in nodes]
    groups = dict(zip(dict.fromkeys(n["area"] for n in nodes),PALETTE,strict=True))
    xyz = [floor[i] for i in indices]
    labels = {n["id"]:n["label"] for n in nodes}
    colors = [groups[n["area"]] for n in nodes]
    edges = list(zip(ids,ids[1:]))
    strips = [floor[a:b+1] for a,b in zip(indices,indices[1:])]
    bypass = alternative(floor,indices,grid)
    if bypass is not None:
        i,j,path = bypass
        mid = len(path)//2
        ids.append("N13")
        labels["N13"] = "Обход"
        xyz.append(path[mid])
        colors.append((104,111,125))
        edges.extend([(ids[i],"N13"),("N13",ids[j])])
        strips.extend([path[:mid+1],path[mid:]])
    lift = [0,0,.26]
    for ident,p,color in zip(ids,xyz,colors):
        rr.log(f"/world/topology/nodes/{ident}",rr.Points3D([p+lift],labels=[ident],show_labels=True,
               colors=color,radii=.13),static=True)
        rr.log(f"/world/topology/nodes/{ident}/name",rr.TextDocument(labels[ident]),static=True)
        half = np.asarray(study["nodes"].get(ident,{}).get("half_extent_m",[.72,.72,.7]))
        corners = np.array([[x,y] for x,y in [(-1,-1),(1,-1),(1,1),(-1,1),(-1,-1)]])
        if study["nodes"].get(ident,{}).get("shape","box") == "ellipse":
            theta = np.linspace(0,2*np.pi,49)
            corners = np.column_stack((np.cos(theta),np.sin(theta)))
        area = np.column_stack((p[:2]+corners*half[:2],np.full(5,p[2]+.16)))
        rr.log(f"/world/topology/regions/{ident}",rr.LineStrips3D([area],colors=[*color,160],radii=.026),
               static=True)
    rr.log("/world/topology/physical",rr.LineStrips3D([p+lift for p in strips],
           colors=(45,65,84),radii=.029),static=True)
    xy = np.array(xyz)[:,:2]*70
    graph("/graphs/global",{k:f"{k} {labels[k]}" for k in ids},xy,edges,colors)
    center = np.mean(xyz,axis=0)
    return center, {"nodes":len(ids),"edges":len(edges),"cycles":len(edges)-len(ids)+1,
                    "bypass":None if bypass is None else [ids[bypass[0]],ids[bypass[1]]],
                    "edge_paths":[{"nodes":pair,"xyz":p.tolist()} for pair,p in zip(edges,strips)]}


def sampled(row, cal, center, half, voxel, stride, shape):
    """Сгруппировать окрашенные точки одного кадра по ячейкам общего объёма."""
    _,rgb,transform,depth = row
    v,u = np.mgrid[stride//2:depth.shape[0]:stride,stride//2:depth.shape[1]:stride]
    uv = np.column_stack((u.ravel(),v.ravel()))
    xyz, valid = backproject_pixels(uv,depth,cal["K"])
    z = xyz[:,2]
    world = xyz @ transform[:3,:3].T+transform[:3,3]
    offset = (world-center)/half
    if shape == "ellipse":
        accepted = (np.linalg.norm(offset[:,:2],axis=1)<=1) & (abs(offset[:,2])<=1)
    else:
        accepted = (abs(offset)<=1).all(axis=1)
    cloud = world[accepted]
    with Image.open(rgb) as image:
        pixels = np.asarray(image.convert("RGB"))
    colors = pixels[v.ravel()[valid],u.ravel()[valid]][accepted]
    ids, index = np.unique(np.floor((cloud-center+half)/voxel).astype(int),axis=0,return_index=True)
    return {tuple(key):(cloud[i],colors[i],z[accepted][i]) for key,i in zip(ids,index)}


def angular(rows, cal):
    """Объединить горизонтальные секторы оптических осей с их полем зрения."""
    grid = np.radians(np.arange(360)+.5)
    yaws = [np.arctan2(t[1,2],t[0,2]) for _,_,t,_ in rows]
    offsets = np.angle(np.exp(1j*(grid[None,:]-np.asarray(yaws)[:,None])))
    return int((abs(offsets)<=cal["horizontal_fov"]/2).any(axis=0).sum())


def log_strategy(node, key, rows, maps, pool, cal, export):
    """Записать облака, прогресс и отдельные слои рёбер выбранной стратегии."""
    center = np.array(node["center_xyz"])
    path = f"/world/study/{node['id']}/{key}"
    detail = f"/study/{node['id']}/{key}"
    xyz = np.array([t[:3,3] for _,_,t,_ in rows])
    camera_xy = xyz[:,:2]-center[:2]
    if np.ptp(camera_xy,axis=0).max()<.01:
        camera_xy = np.array([t[:2,2] for _,_,t,_ in rows])
    camera_xy *= 90
    labels = {str(i):f"{i+1:02}" for i in range(len(rows))}
    edges = {"sequence":[(i,i+1) for i in range(len(rows)-1)],"near":[],"visible":[]}
    colors = {"sequence":(45,99,150),"near":(88,123,105),"visible":(166,99,57)}
    for i,j in combinations(range(len(rows)),2):
        distance = np.linalg.norm(xyz[i]-xyz[j])
        if .01 < distance <= 1.4:
            edges["near"].append((i,j))
        if min(covered(rows[i][2:],rows[j][2:],cal),covered(rows[j][2:],rows[i][2:],cal))>=.20:
            edges["visible"].append((i,j))
    edge_views = []
    for kind,pairs in edges.items():
        g = f"{detail}/graphs/{kind}"
        graph(g,labels,camera_xy,[(str(i),str(j)) for i,j in pairs],[colors[kind]]*len(rows),kind=="sequence")
        if pairs:
            rr.log(f"{path}/edges/{kind}",rr.LineStrips3D([[xyz[i],xyz[j]] for i,j in pairs],
               colors=colors[kind],radii=.024),static=True)
        edge_views.append(bp.Horizontal(spatial("Связи 3D",[f"+ {path}/cameras/**",f"+ {path}/edges/{kind}"],
                                     eye(center,[1,-3,6])),
                         bp.GraphView(name="Схема",origin=g),name=EDGE_NAMES[kind]))
    fused = {}
    counts = defaultdict(int)
    gain = []
    totals = []
    for i,((_,rgb,transform,z),cells) in enumerate(zip(rows,maps,strict=True)):
        log_camera(f"{path}/cameras/{i}",cal,transform,static=True,scale=.24)
        rr.set_time("кадр",sequence=i+1)
        rr.log(f"{detail}/rgb",rr.EncodedImage(path=rgb))
        rr.log(f"{detail}/depth",rr.DepthImage(z,meter=1.,colormap="Viridis"))
        log_camera(f"{path}/active",cal,transform,scale=.27)
        rr.log(f"{path}/active/marker",rr.Points3D([[0,0,0]],colors=(236,149,67),radii=.09))
        old = len(fused)
        for k,(p,color,depth) in cells.items():
            fused.setdefault(k,(p,color,depth,i))
            counts[k]+=1
        gain.append(len(fused)-old)
        totals.append(len(fused))
        rr.log(f"{detail}/metrics/gain",rr.Scalars(gain[-1]))
        rr.log(f"{detail}/metrics/coverage",rr.Scalars(len(fused)/len(pool)))
        rr.log(f"{detail}/metrics/redundancy",rr.Scalars(1-len(fused)/max(1,sum(counts.values()))))
        if cells:
            rr.log(f"{path}/single",rr.Points3D([v[0] for v in cells.values()],
                   colors=[v[1] for v in cells.values()],radii=.028))
        else:
            rr.log(f"{path}/single",rr.Clear.flat())
        vals = list(fused.values())
        if vals:
            rr.log(f"{path}/fused",rr.Points3D([v[0] for v in vals],colors=[v[1] for v in vals],radii=.034))
    rr.reset_time()
    vals = list(fused.values())
    points = [v[0] for v in vals]
    np.savez_compressed(export / f"{node['id']}-{key}.npz", xyz=np.asarray(points),
                        rgb=np.asarray([v[1] for v in vals],dtype=np.uint8),
                        optical_z=[v[2] for v in vals], first_observation=[v[3] for v in vals],
                        observation_count=[counts[k] for k in fused])
    t = np.clip(np.array([v[2] for v in vals])/8,0,1)
    depth_colors = np.column_stack((50+190*t,145-50*t,210-145*t)).astype(np.uint8)
    rr.log(f"{path}/complete",rr.Points3D(points,colors=[v[1] for v in vals],radii=.035),static=True)
    rr.log(f"{path}/by_depth",rr.Points3D(points,colors=depth_colors,radii=.035),static=True)
    rr.log(f"{path}/by_observation",rr.Points3D(points,colors=[tuple(int(255*c) for c in hsv_to_rgb(v[3]/12,.57,.79)) for v in vals],radii=.035),static=True)
    rr.log(f"{path}/support",rr.Points3D(list(pool.values()),colors=[
           (160,64,69) if k not in fused else (224,170,89) if counts[k]==1 else (56,139,112)
           for k in pool],radii=.035),static=True)
    views = [spatial(name,[f"+ {path}/{entity}",f"+ {path}/active/**",
                           f"+ {path}/cameras/**"],eye(center,[2,-4,6]))
             for name,entity in (("RGB · накопление","fused"),("RGB · итог","complete"),("Одна камера","single"),
                                 ("Глубина · итог","by_depth"),("Источник · итог","by_observation"),
                                 ("Кратность · итог","support"))]
    overlap = [len(a.keys()&b.keys())/max(1,len(a.keys()|b.keys())) for a,b in zip(maps,maps[1:])]
    positions = np.unique(np.round(xyz,4),axis=0)
    metrics = {"frames":len(rows),"positions":len(positions),"azimuth_deg":angular(rows,cal),
               "span_m":float(np.linalg.norm(positions[:,None]-positions[None,:],axis=2).max()),
               "voxels":len(fused),"fraction_of_pool":len(fused)/len(pool),
               "repeated_voxels":sum(c>1 for c in counts.values()),
               "redundancy":1-len(fused)/max(1,sum(counts.values())),
               "neighbor_jaccard_mean":float(np.mean(overlap)),"gain":gain,"camera_ids":[r[0] for r in rows],
               "links":edges,"T_world_optical":[r[2].tolist() for r in rows],
               "cumulative":totals,"edges":{kind:len(pairs) for kind,pairs in edges.items()}}
    images = bp.Vertical(bp.Spatial2DView(name="RGB",origin=f"{detail}/rgb"),
                         bp.Spatial2DView(name="Depth",origin=f"{detail}/depth"))
    return bp.Horizontal(bp.Tabs(*views,bp.Tabs(*edge_views,name="Мини-графы"),active_tab=1),images,
                         name=f"{key} · {NAMES[key]}",column_shares=[1.6,1]),metrics


def comparison_view(ident,node,rows,cal,statistics,flagged):
    """Четыре стратегии в одинаковом масштабе и отдельная легенда метрик."""
    center = np.asarray(node["center_xyz"])
    half = np.asarray(node["half_extent_m"])
    dense = [sampled(row,cal,center,half,.045,2,node.get("shape","box")) for row in rows]
    clouds, cameras = [], []
    for key,ids in node["strategies"].items():
        root = f"/world/study/{ident}/{key}"
        cells = {}
        for i in ids:
            for k,v in dense[i].items():
                cells.setdefault(k,v)
        rr.log(f"{root}/dense_rgb",rr.Points3D([v[0] for v in cells.values()],
               colors=[v[1] for v in cells.values()],radii=.022),static=True)
        clouds.append(spatial(f"{key} · {NAMES[key]}",[f"+ {root}/dense_rgb"],eye(center,[2,-5,7])))
        cameras.append(spatial(f"{key} · {NAMES[key]}",[f"+ {root}/cameras/**"],eye(center,[.5,-1,7])))
    note = ["| Стратегия | Позиции | Размах, м | Азимут, ° | Доля объединения A–D | Избыточность | Jaccard соседей |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for key,m in statistics.items():
        note.append(f"| {key} | {m['positions']} | {m['span_m']:.2f} | {m['azimuth_deg']} | "
                    f"{m['fraction_of_pool']:.1%} | {m['redundancy']:.1%} | {m['neighbor_jaccard_mean']:.1%} |")
    definition = ("**Доля объединения A–D** — доля вокселей стратегии в общем наборе поверхностей, "
                  "которые увидела хотя бы одна стратегия. Пустое пространство и поверхности вне набора "
                  "в знаменатель не входят. Воксель метрик 0,12 м. Облака по истинным позам, отображение "
                  "0,045 м с шагом Depth 2 px.\n\n"
                  "**Размах** — максимальное расстояние между камерами. **Азимут** — объединение "
                  "горизонтальных FOV без поправки на окклюзии. **Избыточность** — доля повторных "
                  "попаданий в ячейки. **Jaccard** — среднее пересечение / объединение соседних кадров.")
    if flagged:
        definition += "\n\nDepth не прошёл контроль: " + ", ".join(flagged) + "."
    path = f"/study/{ident}/comparison"
    rr.log(path,rr.TextDocument("\n".join(note)+"\n\n"+definition,
           media_type=rr.MediaType.MARKDOWN),static=True)
    return bp.Tabs(bp.Grid(*clouds,grid_columns=2,name="Итоговые RGB-облака"),
                   bp.Grid(*cameras,grid_columns=2,name="Схемы камер"),
                   bp.TextDocumentView(name="Метрики и ограничения",origin=path),name="Сравнение A–D")


def build_details(study,capture,cal,export,strategy_tab=0,*,comparison=False):
    """Переиспользовать локальные стратегии в разных рабочих областях Rerun."""
    node_views,node_reports = [],{}
    for ident,node in study["nodes"].items():
        rows = observations(capture,node["role"],range(len(read(
            capture/"sensor"/node["role"]/"observations.json"))),cal)
        center = np.array(node["center_xyz"])
        cells = [sampled(row,cal,center,np.asarray(node["half_extent_m"]),
                         study["voxel_m"],study["pixel_stride"],node.get("shape","box")) for row in rows]
        pool = {k:v[0] for m in cells for k,v in m.items()}
        views = []
        statistics = {}
        for key,ids in node["strategies"].items():
            view, statistics[key] = log_strategy(node,key,[rows[i] for i in ids],[cells[i] for i in ids],pool,cal,export)
            views.append(view)
        for kind,name in (("coverage","Доля объединения A–D"),("gain","Новые воксели за кадр"),
                          ("redundancy","Избыточность")):
            patterns = [f"+ /study/{ident}/{k}/metrics/{kind}" for k in NAMES]
            views.append(bp.TimeSeriesView(name=name,origin=f"/study/{ident}",contents=patterns))
        checks = read(capture/"simulation"/f"{node['role']}_checks.json")
        flagged = [c["id"] for c in checks if not c["depth_ray_check"]["passed"]]
        warning = ("Проверка Depth по лучам не пройдена: " + ", ".join(flagged) + ".\n\n") if flagged else ""
        summary = ["| Стратегия | Позы | Азимут | Доля объединения A–D | Jaccard соседей |",
                   "|---|---:|---:|---:|---:|"]
        for key,m in statistics.items():
            summary.append(f"| {key} | {m['positions']} | {m['azimuth_deg']}° | "
                           f"{m['fraction_of_pool']:.1%} | {m['neighbor_jaccard_mean']:.1%} |")
        rr.log(f"/study/{ident}/summary",rr.TextDocument(
               "### Эталонные облака по истинным позам\n\n"+warning+"\n".join(summary),
               media_type=rr.MediaType.MARKDOWN),static=True)
        if comparison:
            views.insert(0,comparison_view(ident,node,rows,cal,statistics,flagged))
        else:
            views.insert(0,bp.TextDocumentView(name="Сравнение A–D",origin=f"/study/{ident}/summary"))
        node_views.append(bp.Tabs(*views,name=f"{ident} · стратегии",active_tab=strategy_tab))
        node_reports[ident] = {**node,"pool_voxels":len(pool),"strategies":statistics,"depth_audit_flagged":flagged}
    return node_views,node_reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture",type=Path,default=ROOT/".lab/dust2/place-study")
    parser.add_argument("--view",type=int,default=0,help="Начальная вкладка Rerun")
    parser.add_argument("--strategy",type=int,default=0,help="Начальная подвкладка узла")
    parser.add_argument("--grid",type=Path,default=ROOT/".lab/dust2/place-grid")
    parser.add_argument("--output",type=Path,default=ROOT/".lab/rerun/dust2-place-study.rrd")
    args = parser.parse_args()
    study = read(args.capture/"study.json")
    topology = read(ROOT/".lab/dust2/topology-demo/design.json")
    baseline = ROOT/".lab/dust2/original-extended"
    floor = np.array(read(baseline/"simulation/routes.json")[topology["route"]]["floor_xyz_m"])
    grid = read(args.grid/"simulation/geometry.json")["route_selection"]["verified_grid"]
    cal = read(args.capture/"sensor/camera.json")
    export = args.output.with_name(args.output.stem+"-clouds")
    export.mkdir(parents=True,exist_ok=True)
    rr.init(f"visual-localization.dust2-place-study.{args.view}",strict=True)
    rr.save(args.output)
    rr.log("/world",rr.ViewCoordinates.RFU,static=True)
    rr.log("/world/map",rr.Transform3D(mat3x3=GLTF_TO_WORLD),
           rr.Asset3D(path=ROOT/".lab/rerun/dust2-textured-lite.glb"),static=True)
    center,global_metrics = log_map(topology,study,floor,grid)
    diagnostic = []
    with np.load(baseline/"simulation/viewer_meshes.npz",allow_pickle=False) as meshes:
        for key,label,color in (("physical","Коллизии",(138,163,182)),
                                ("navigation","NavMesh",(133,174,157))):
            path = f"/world/diagnostics/{key}"
            rr.log(path,rr.Mesh3D(vertex_positions=meshes[f"{key}_vertices"],
                   triangle_indices=meshes[f"{key}_triangles"],albedo_factor=color),static=True)
            diagnostic.append(spatial(label,[f"+ {path}","+ /world/topology/**"],eye(center,[2,-4,25])))
    diagnostics = bp.Tabs(*diagnostic,name="Диагностика")
    filters = ["+ /world/map","+ /world/topology/**"]
    maps = bp.Tabs(spatial("Сеть и области",filters,eye(center,[2,-4,25])),
                   spatial("Вся Dust II",filters,eye([24,16,0],[4,-66,180])),name="Карта")
    report = {"global":global_metrics,"nodes":{}}
    node_views,report["nodes"] = build_details(study,args.capture,cal,export,args.strategy)
    legacy = read(ROOT/".lab/dust2/topology-demo/design.json")["capture"]["yaw_node"]
    if legacy in study["nodes"]:
        node = study["nodes"][legacy]
        source = ROOT/".lab/dust2/topology-demo"
        angles = read(source/"angles.json")
        old_views = []
        for n in (1,4,8):
            from lab_rerun_dust2_topology import mode
            directions = list(range(0,360,360//n))
            rows = observations(source,"reference",[angles.index(a) for a in directions],cal)
            old_views.append(mode(f"legacy{n}",str(n),[f"{a}°" for a in directions],rows,cal,
                                  np.asarray(node["center_xyz"]),PALETTE[0],node=legacy))
        node_views.append(bp.Tabs(*old_views,name="Пилот · 1/4/8"))
        # Для прежних режимов исходная шкала содержит кадр 0.
    blueprint = bp.Blueprint(bp.Tabs(maps,bp.GraphView(name="Глобальный граф",origin="/graphs/global"),*node_views,diagnostics,active_tab=args.view),
                             bp.TimePanel(timeline="кадр",state="expanded",play_state="paused"),
                             auto_layout=False,auto_views=False)
    rr.send_blueprint(blueprint,make_active=True,make_default=True)
    rr.get_data_recording().flush()
    write_json(args.output.with_suffix(".json"),report)
    print(args.output)


if __name__=="__main__":
    main()
