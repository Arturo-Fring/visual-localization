"""Демонстрационная топология Dust II и инспекция камер в Rerun."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as bp

from lab_rerun import ROOT, WHITE, log_camera
from lab_dust2_assets import GLTF_TO_WORLD
from uirs.research.lab import verify_file

PALETTE = [(49,107,139),(159,96,59),(53,119,102),(115,86,142)]


def read(path):
    """Загрузить метаданные."""
    return json.loads(path.read_text())


def graph(path, labels, xy, edges, colors, directed=False):
    """Записать один тип рёбер с собственным представлением графа."""
    ids = list(labels)
    rr.log(path, rr.GraphNodes(ids, labels=list(labels.values()), positions=xy,
                              colors=colors, radii=5, show_labels=True),
           rr.GraphEdges(edges, graph_type="directed" if directed else "undirected"), static=True)


def eye(center, offset):
    """Установить начальную камеру трёхмерного вида."""
    return bp.EyeControls3D(position=np.asarray(center)+offset, look_target=center, eye_up=[0,0,1])


def spatial(name, filters, controls):
    """Показать выбранные сущности в общей мировой системе."""
    return bp.Spatial3DView(name=name, origin="/world", contents=filters,
                            eye_controls=controls, background=WHITE, line_grid=False)


def covered(a, b, calibration):
    """Доля пикселей A, видимых также в B по согласованному optical Z."""
    ta,za = a
    tb,zb = b
    k = np.asarray(calibration["K"]).reshape(3,3)
    v,u = np.mgrid[4:za.shape[0]:12,4:za.shape[1]:12]
    z = za[v,u].ravel()
    ok = np.isfinite(z)
    rays = np.column_stack((u.ravel()[ok],v.ravel()[ok],np.ones(ok.sum())))
    xyz = (rays @ np.linalg.inv(k).T)*z[ok,None]
    target = (xyz @ ta[:3,:3].T + ta[:3,3]-tb[:3,3]) @ tb[:3,:3]
    projected = target @ k.T
    valid = target[:,2] > .05
    projected = projected[valid,:2]/projected[valid,2,None]
    x,y = np.rint(projected).astype(int).T
    in_image = (x>=0)&(y>=0)&(x<zb.shape[1])&(y<zb.shape[0])
    return np.count_nonzero(abs(zb[y[in_image],x[in_image]]-target[valid,2][in_image])<.15)/max(1,ok.sum())


def observations(root, role, indices, calibration):
    """Прочитать RGB-D и оценочные позы без изменения исходных наборов."""
    sensor = root/"sensor"
    rows = read(sensor/role/"observations.json")
    result = []
    for index in indices:
        row = rows[index]
        truth = read(root/"simulation/evaluation"/f"{row['id']}.json")
        rgb, depth = (sensor/row[key] for key in ("rgb","depth"))
        if row["stamp_ns"] != truth["stamp_ns"] or not all(
                verify_file(path,row["sha256"][path.name]) for path in (rgb,depth)):
            raise ValueError(f"Несогласованный кадр {row['id']}")
        z = np.load(depth,allow_pickle=False)
        if z.shape != (calibration["height"],calibration["width"]) or z.dtype != np.float32:
            raise ValueError(f"Неверный формат глубины {depth}")
        result.append((row["id"],rgb,np.asarray(truth["T_world_optical"]),z))
    return result


def mode(group, title, labels, rows, calibration, center, color, sequence=False, node=None):
    """Панель протокола с неподвижными фрустумами и выбором кадра по шкале."""
    root = f"/world/observations/{group}"
    panel = f"/detail/{group}"
    graph_root = f"/graphs/{group}"
    xyz = np.array([t[:3,3] for _,_,t,_ in rows])
    xy = xyz[:,:2]-xyz[:,:2].mean(axis=0)
    if np.ptp(xy,axis=0).max()<.01:
        xy = np.array([t[:2,2] for _,_,t,_ in rows])
    xy *= 100/max(.5,np.ptp(xy,axis=0).max())
    ids = {str(i):label for i,label in enumerate(labels)}
    sequential = [(str(i),str(i+1)) for i in range(len(rows)-1)] if sequence else []
    nearby, visible = [], []
    for i,j in combinations(range(len(rows)),2):
        distance = np.linalg.norm(xyz[i]-xyz[j])
        if .01 < distance <= 1.4:
            nearby.append((str(i),str(j)))
        a,b = ((rows[k][2],rows[k][3]) for k in (i,j))
        if min(covered(a,b,calibration),covered(b,a,calibration)) >= .20:
            visible.append((str(i),str(j)))
    for kind,edges in (("sequence",sequential),("nearby",nearby),("visible",visible)):
        graph(f"{graph_root}/{kind}",ids,xy,edges,[color]*len(rows),kind=="sequence")
    for i,(_,rgb,t,z) in enumerate(rows):
        log_camera(f"{root}/frustums/{i:02}",calibration,t,static=True,scale=.24)
        rr.set_time("кадр",sequence=i)
        rr.log(f"{panel}/rgb",rr.EncodedImage(path=rgb))
        rr.log(f"{panel}/depth",rr.DepthImage(z,meter=1.,colormap="Viridis"))
        log_camera(f"{root}/active",calibration,t,scale=.26)
        rr.log(f"{root}/active/camera/depth",rr.DepthImage(z,meter=1.,point_fill_ratio=.47))
        rr.log(f"{root}/active/marker",rr.Points3D([[0,0,0]],colors=color,radii=.07))
        rr.log(f"{panel}/note",rr.TextDocument(f"{i+1}/{len(rows)} · {labels[i]} · {rows[i][0]}"))
    # Для коротких режимов на общей шкале последний кадр остаётся видимым.
    rr.reset_time()
    local = spatial("Фрустумы",["+ /world/map",f"+ /world/topology/nodes/{node}",
                     f"+ {root}/frustums/**",f"+ {root}/active/marker"],eye(center,[1,-3,3.8]))
    cloud = spatial("Облако выбранной камеры",[f"+ {root}/active/**"],eye(center,[2,-3,2]))
    graphs = bp.Tabs(*[bp.GraphView(name=name,origin=f"{graph_root}/{key}") for key,name in
                       (("sequence","Последовательность"),("nearby","Близость"),("visible","Общая видимость"))])
    images = bp.Vertical(bp.Spatial2DView(name="RGB",origin=f"{panel}/rgb"),
                         bp.Spatial2DView(name="Depth",origin=f"{panel}/depth"),
                         bp.TextDocumentView(name="Кадр",origin=f"{panel}/note"),
                         row_shares=[1,1,.20])
    print(title,len(rows),"sequence/nearby/visible",len(sequential),len(nearby),len(visible))
    return bp.Horizontal(bp.Tabs(local,cloud,graphs,name="Камеры и связи"),images,
                         name=title,column_shares=[1.55,1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"configs/scenarios/dust2-topology-demo.json")
    parser.add_argument("--capture",type=Path,default=ROOT/".lab/dust2/topology-demo")
    parser.add_argument("--output",type=Path,default=ROOT/".lab/rerun/dust2-original-topology.rrd")
    parser.add_argument("--mode-tab",type=int,default=0)
    parser.add_argument("--tab",type=int,default=0,help="Начальная вкладка для проверочного снимка")
    args = parser.parse_args()
    design = read(args.config)
    captured = read(args.capture/"design.json")
    def capture_geometry(data):
        spec = data["capture"]
        center = next(n["waypoint"] for n in data["nodes"] if n["id"] == spec["yaw_node"])
        return data["route"], center, spec["spatial_waypoints"]
    if capture_geometry(design) != capture_geometry(captured):
        raise ValueError("Изменились точки съёмки. Снимите новый набор камер для этой конфигурации.")
    baseline = ROOT/".lab/dust2/original-extended"
    floor = np.array(read(baseline/"simulation/routes.json")[design["route"]]["floor_xyz_m"])
    nodes = design["nodes"]
    by_id = {n["id"]:n for n in nodes}
    indices = [n["waypoint"] for n in nodes]
    if len(by_id)!=len(nodes) or indices!=sorted(set(indices)) or not all(0<=i<len(floor) for i in indices):
        raise ValueError("ID и опорные точки должны быть уникальны, точки идут по маршруту")
    groups = dict(zip(dict.fromkeys(n["area"] for n in nodes),PALETTE,strict=True))
    center = floor[indices].mean(axis=0)
    markers = floor[indices]+[0,0,.32]
    colors = [groups[n["area"]] for n in nodes]
    labels = {n["id"]:f"{n['id']}  {n['label']}" for n in nodes}
    links = list(zip(labels,list(labels)[1:]))
    rr.init(f"visual-localization.dust2-topology.{args.tab}",strict=True)
    rr.save(args.output)
    rr.log("/world",rr.ViewCoordinates.RFU,static=True)
    rr.log("/world/map",rr.Transform3D(mat3x3=GLTF_TO_WORLD),
           rr.Asset3D(path=ROOT/".lab/rerun/dust2-textured-lite.glb"),static=True)
    for i,(ident,label) in enumerate(labels.items()):
        rr.log(f"/world/topology/nodes/{ident}",rr.Points3D(markers[i:i+1],labels=[ident],
               colors=colors[i],radii=.15,show_labels=True),static=True)
        rr.log(f"/world/topology/nodes/{ident}/details",rr.TextDocument(
               f"Демонстрационный узел {label}. Область «{nodes[i]['area']}». Точка {indices[i]} проверенного проезда."),
               static=True)
    strips = [floor[a:b+1]+[0,0,.32] for a,b in zip(indices,indices[1:])]
    rr.log("/world/topology/physical",rr.LineStrips3D(strips,colors=(67,82,94),radii=.032),static=True)
    graph("/graphs/global",labels,np.column_stack((np.arange(len(nodes))*100,
          np.sin(np.arange(len(nodes))*.55)*50)),links,colors)
    map_filters = ["+ /world/map","+ /world/topology/**"]
    overview = map_filters + [f"+ /world/observations/{group}/frustums/**"
                              for group in ("yaw4","spatial","sequence")]
    maps = bp.Tabs(spatial("Узлы на карте",map_filters,eye(center,[3,-6,32])),
                   spatial("Вся Dust II",map_filters,eye([24,16,0],[4,-66,180])),
                   spatial("Группы камер",overview,eye(center,[3,-6,25])),name="Карта")
    cal = read(args.capture/"sensor/camera.json")
    specs = design["capture"]
    angle_values = read(args.capture/"angles.json")
    views = []
    for count in (1,4,8,12):
        angles = list(range(0,360,360//count))
        n = by_id[specs["yaw_node"]]
        rows = observations(args.capture,"reference",[angle_values.index(a) for a in angles],cal)
        views.append(mode(f"yaw{count}",("Одиночный кадр" if count==1 else f"{count} направлений"),[f"{a}°" for a in angles],
                          rows,cal,floor[n["waypoint"]],groups[n["area"]],node=n["id"]))
    for key,title,root,role,idx,seq in (
        ("spatial","Разные позиции",args.capture,"query",range(len(specs["spatial_waypoints"])),False),
        ("sequence","Проезд через узел",baseline,design["route"],specs["sequence_frames"],True),
    ):
        n = by_id[specs[key+"_node"]]
        rows = observations(root,role,idx,cal)
        views.append(mode(key,f"{n['id']} · {title}",[f"{i+1:02}" for i in range(len(rows))],
                          rows,cal,floor[n["waypoint"]],groups[n["area"]],seq,node=n["id"]))
    diagnostic = []
    with np.load(baseline/"simulation/viewer_meshes.npz",allow_pickle=False) as meshes:
        for key,color,label in (("physical",(138,163,182),"Коллизии"),("navigation",(133,174,157),"NavMesh")):
            path = f"/world/diagnostics/{key}"
            rr.log(path,rr.Mesh3D(vertex_positions=meshes[f"{key}_vertices"],
                   triangle_indices=meshes[f"{key}_triangles"],albedo_factor=color),static=True)
            diagnostic.append(spatial(label,[f"+ {path}","+ /world/topology/**"],eye(center,[2,-8,22])))
    blueprint = bp.Blueprint(bp.Tabs(maps,bp.GraphView(name="Глобальный граф",origin="/graphs/global"),
                             bp.Tabs(*views[:4],name=f"{specs['yaw_node']} · Вращение",active_tab=args.mode_tab),
                             *views[4:],bp.Tabs(*diagnostic,name="Диагностика"),active_tab=args.tab),
                             bp.TimePanel(timeline="кадр",state="expanded",play_state="paused"),
                             bp.SelectionPanel(expanded=False),auto_layout=False,auto_views=False)
    rr.send_blueprint(blueprint,make_active=True,make_default=True)
    rr.get_data_recording().flush()
    print(len(nodes),len(links),args.output)


if __name__=="__main__":
    main()
