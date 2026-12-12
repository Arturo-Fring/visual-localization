"""Глобальное пространство Dust II и сравнение локальных стратегий."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import rerun as rr
import rerun.blueprint as bp

from lab_rerun_dust2_places import (ROOT, GLTF_TO_WORLD, build_details, eye, graph,
                                   observations, read, spatial)
from lab_dust2_global_graph import certified_graph
from uirs.research.lab import write_json
from uirs.research.rgbd import backproject_pixels

COLORS = [(100,181,224),(232,152,113),(116,200,153),(193,163,232),
          (232,196,110),(106,202,206),(209,190,173)]


def map_views(nodes, edges, colors):
    """Согласованные 3D, план XY и абстрактная схема."""
    xyz = np.asarray([n["xyz_m"] for n in nodes.values()])
    center = (xyz.max(axis=0)+xyz.min(axis=0))/2
    extent = max(np.ptp(xyz,axis=0))
    lift = [0,0,.85]
    rr.log("/world/map",rr.Transform3D(mat3x3=GLTF_TO_WORLD),
           rr.Asset3D(path=ROOT/".lab/rerun/dust2-textured-lite.glb"),static=True)
    rr.log("/world/network/edges",rr.LineStrips3D(
           [np.array(e["xyz_m"])+lift for e in edges],colors=(25,37,48),radii=.19),static=True)
    rr.log("/world/network/edge_highlight",rr.LineStrips3D(
           [np.array(e["xyz_m"])+lift+[0,0,.13] for e in edges],
            colors=(235,235,219),radii=.084),static=True)
    rr.log("/plan/edges",rr.LineStrips2D(
           [np.array(e["xyz_m"])[:,:2]*[1,-1] for e in edges],colors=(83,101,110),radii=.16),static=True)
    for (ident,node),color in zip(nodes.items(),colors,strict=True):
        p = np.array(node["xyz_m"])
        rr.log(f"/world/network/nodes/{ident}",rr.Points3D([p+lift],labels=[ident],show_labels=True,
               colors=color,radii=.33),static=True)
        rr.log(f"/plan/nodes/{ident}",rr.Points2D([p[:2]*[1,-1]],labels=[ident],show_labels=True,
               colors=color,radii=.36),static=True)
    # Схема разворачивает географические компоненты в собственных блоках.
    groups = defaultdict(list)
    for i,ident in enumerate(nodes):
        groups[nodes[ident]["component"]].append(i)
    layout = np.zeros((len(nodes),2))
    for row,indices in enumerate(groups.values()):
        p = xyz[indices,:2]
        norm = (p-p.mean(axis=0))/max(float(np.ptp(p,axis=0).max()),1)
        layout[indices] = norm*[470,-370]+[560*(row%3),440*(row//3)]
    graph("/graphs/global",{k:f"{k} {n['label']}" for k,n in nodes.items()},layout,
          [tuple(e["ends"]) for e in edges],colors)
    bounds = xyz[:,:2]*[1,-1]
    side = bp.VisualBounds2D(x_range=[float(bounds[:,0].min()-5),float(bounds[:,0].max()+5)],
                             y_range=[float(bounds[:,1].min()-5),float(bounds[:,1].max()+5)])
    legends = ["Путь каждой линии проверен для модели платформы. "
               "Номер компоненты показывает текущие границы связности. "
               "Названия передают окрестности ориентиров.\n", "| ID | Ориентир | Область | Компонента |","|---|---|---|---:|"]
    legends.extend(f"| {k} | {n['label']} | {n['area']} | {n['component']+1} |" for k,n in nodes.items())
    rr.log("/info/places",rr.TextDocument("\n".join(legends),media_type=rr.MediaType.MARKDOWN),static=True)
    return bp.Horizontal(bp.Tabs(
        spatial("Текстурированная карта сверху",["+ /world/map","+ /world/network/**"],
                eye(center,[0,-.01,max(155,extent*1.65)])),
        bp.Spatial2DView(name="План переходов XY",origin="/plan",background=(30,36,43),visual_bounds=side),
        bp.GraphView(name="Абстрактный граф",origin="/graphs/global")),
        bp.TextDocumentView(name="Узлы и области",origin="/info/places"),name="Пространство",column_shares=[3,1.3])


def geometric_matrix(nodes,spec,study,cal):
    """Сравнить поверхности только там, где есть ранее снятый RGB-D."""
    baseline = ROOT/".lab/dust2/original-extended"
    capture = ROOT/".lab/dust2/place-study"
    ids = list(nodes)
    centers = np.asarray([n["xyz_m"] for n in nodes.values()])
    sets = {ident:set() for ident in ids}
    sources = defaultdict(set)
    size = spec["geometry_voxel_m"]

    def add(ident,row,source):
        name,_,t,z = row
        v,u = np.mgrid[3:z.shape[0]:6,3:z.shape[1]:6]
        xyz,_ = backproject_pixels(np.column_stack((u.ravel(),v.ravel())),z,cal["K"])
        points = xyz@t[:3,:3].T+t[:3,3]
        vox = np.unique(np.floor(points/size).astype(int),axis=0)
        sets[ident].update(map(tuple,vox))
        sources[ident].add(f"{source}/{name}")

    for role in ("reference","query"):
        count = len(read(baseline/"sensor"/role/"observations.json"))
        for row in observations(baseline,role,range(count),cal):
            distance = np.linalg.norm(centers-(row[2][:3,3]-[0,0,.55]),axis=1)
            i = int(distance.argmin())
            if distance[i]<=spec["anchor_radius_m"]:
                add(ids[i],row,f"extended/{role}")
    for ident,node in study["nodes"].items():
        if ident not in sets:
            continue
        role = node["role"]
        checks = read(capture/"simulation"/f"{role}_checks.json")
        good = [i for i,c in enumerate(checks) if c["depth_ray_check"]["passed"]]
        for row in observations(capture,role,good,cal):
            add(ident,row,f"place/{role}")
    overlap = [[len(sets[a]&sets[b])/len(sets[a]|sets[b]) if sets[a] and sets[b] else None
                for b in ids] for a in ids]
    distance = np.linalg.norm(centers[:,None]-centers[None,:],axis=2)
    return overlap,distance,{k:len(v) for k,v in sources.items()}


def matrix_image(ids,values,overlap):
    """Тепловая карта с подписанными осями и явным отсутствием данных."""
    cell,pad = 29,44
    n = len(ids)
    image = Image.new("RGB",(pad+n*cell,pad+n*cell),(248,249,250))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=12)
    for i,a in enumerate(ids):
        off = pad+i*cell
        draw.text((off+1,19),a,fill=(32,45,54),font=font)
        draw.text((4,off+8),a,fill=(32,45,54),font=font)
        for j,value in enumerate(values[i]):
            left = pad+j*cell
            missing = value is None or not np.isfinite(value)
            if missing:
                color = (220,225,230)
            else:
                t = np.sqrt(np.clip(value,0,1)) if overlap else min(value/100,1)
                color = tuple(int(a+(b-a)*t) for a,b in zip((240,247,247),(28,104,130)))
            draw.rectangle((left,off,left+cell-2,off+cell-2),fill=color)
            if not missing:
                label = str(round(value*100 if overlap else value))
                draw.text((left+3,off+7),label,fill=(20,38,47) if t<.56 else (255,255,255),font=font)
    return np.asarray(image)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/scenarios/dust2-global-study.json")
    parser.add_argument("--audit",type=Path,default=ROOT/".lab/dust2/global-audit-connected.json")
    parser.add_argument("--output",type=Path,default=ROOT/".lab/rerun/dust2-global-study.rrd")
    parser.add_argument("--view",type=int,default=0)
    args = parser.parse_args()
    spec,audit = read(args.config),read(args.audit)
    if (audit["step_m"] != spec["audit_step_m"]
            or audit["origin_xy_m"] != spec["audit_origin_xy_m"]
            or audit["nav_delta_limit_m"] != spec["nav_delta_limit_m"]):
        raise ValueError("Параметры решётки изменились: повторите геометрический аудит")
    nodes,edges,stats = certified_graph(audit,spec)
    capture = ROOT/".lab/dust2/place-study"
    study,cal = read(capture/"study.json"),read(capture/"sensor/camera.json")
    ids = list(nodes)
    areas = dict(zip(dict.fromkeys(n["area"] for n in nodes.values()),COLORS))
    rr.init(f"visual-localization.dust2-global-study.{args.view}",strict=True)
    rr.save(args.output)
    rr.log("/world",rr.ViewCoordinates.RFU,static=True)
    maps = map_views(nodes,edges,[areas[n["area"]] for n in nodes.values()])
    overlap,distance,counts = geometric_matrix(nodes,spec,study,cal)
    measured = [i for i,k in enumerate(ids) if counts.get(k)]
    if measured:
        observed = [[overlap[i][j] for j in measured] for i in measured]
        rr.log("/matrices/observed",rr.Image(matrix_image([ids[i] for i in measured],observed,True)),static=True)
    rr.log("/matrices/overlap",rr.Image(matrix_image(ids,overlap,True)),static=True)
    rr.log("/matrices/distance",rr.Image(matrix_image(ids,distance,False)),static=True)
    rr.log("/matrices/legend",rr.TextDocument(
           f"Геометрическое перекрытие — Jaccard общих мировых вокселей {spec['geometry_voxel_m']} м "
           "по имеющимся RGB-D и истинным позам. Числа в %. Серые клетки означают отсутствие данных. "
           "Параметр зависит от направлений съёмки и окклюзий. Матрица расстояний показывает расстояния "
           "между центрами в метрах. Подтверждённых дескрипторов для этих кадров нет."),static=True)
    matrix_views = [bp.Spatial2DView(name="Вся сеть · перекрытие, %",origin="/matrices/overlap"),
                    bp.Spatial2DView(name="Между центрами, м",origin="/matrices/distance")]
    if measured:
        matrix_views.insert(0,bp.Spatial2DView(name="Узлы с RGB-D · перекрытие, %",origin="/matrices/observed"))
    matrices = bp.Horizontal(bp.Tabs(*matrix_views),
                             bp.TextDocumentView(name="Как читать",origin="/matrices/legend"),name="Матрицы",
                             column_shares=[3,1])
    export = args.output.with_name(args.output.stem+"-clouds")
    export.mkdir(exist_ok=True,parents=True)
    details,measurements = build_details(study,capture,cal,export,comparison=True)
    blueprint = bp.Blueprint(bp.Tabs(maps,matrices,*details,active_tab=args.view),
                             bp.TimePanel(timeline="кадр",state="collapsed",play_state="paused"),
                             auto_layout=False,auto_views=False)
    rr.send_blueprint(blueprint,make_active=True,make_default=True)
    rr.get_data_recording().flush()
    write_json(args.output.with_suffix(".json"),{"nodes":nodes,"edges":edges,"audit_summary":stats,
               "geometry_overlap":overlap,"center_distance_m":distance.tolist(),"matrix_node_order":ids,
               "rgbd_frames_by_node":counts,"local_study":measurements})
    print(len(nodes),len(edges),stats)


if __name__=="__main__":
    main()
