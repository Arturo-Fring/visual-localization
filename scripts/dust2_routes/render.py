"""Запись Rerun для проходимости и автоматически выбранных поз камеры."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np
import rerun as rr
import rerun.blueprint as bp

from planner import Network, keyframes, headings

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
OUTPUT = LAB / ".lab/dust2/routes"
sys.path[:0] = [str(LAB/"scripts"),str(LAB)]
from lab_rerun_dust2_global import GLTF_TO_WORLD
from lab_rerun_dust2_topology import eye, graph, read, spatial
from uirs.research.lab import write_json

COLORS = [(17,112,159),(183,90,35),(42,129,91),(145,87,151),(196,142,38),(46,140,146)]
REASONS = {
    "floor_missing_or_steep":"нет опоры или наклон грани выше 8°",
    "floor_slope_step_or_nav_mismatch":"уклон, неровность или расхождение с высотой хорды",
    "longitudinal_step":"продольный перепад",
    "physical_intersection":"пересечение корпуса с коллизионной поверхностью",
    "visual_intersection":"пересечение видимой геометрии",
    "endpoint_mismatch":"высота конца не совпала с опорой",
    "visual_floor_disagreement":"визуальный пол расходится с физической опорой",
    "passed":"прямая проверена",
}


def join(network, ids):
    """Собрать ломаную исходных проверенных отрезков."""
    return np.concatenate([network.positions[ids[0]][None],
                           *(network.edges[a,b][1:] for a,b in zip(ids,ids[1:]))])


def routes_and_nodes(network,routes,spec):
    """Включить подтверждённые развилки, сохранить пути и ориентации."""
    neighbors=defaultdict(set)
    for path in routes.values():
        for a,b in zip(path,path[1:]):
            neighbors[a].add(b)
            neighbors[b].add(a)
    report,vertices,edges={},{},[]
    for name,ids in routes.items():
        sampled=join(network,ids)
        index=np.cumsum([0,*[len(network.edges[a,b])-1 for a,b in zip(ids,ids[1:])]])
        waypoint={int(i):key for i,key in zip(index,ids)}
        forced={i:key for i,key in waypoint.items() if len(neighbors[key])>=3}
        chosen=keyframes(sampled,spec["distance_m"],spec["yaw_deg"],forced)
        yaw=headings(sampled)
        labels=[]
        for i in chosen:
            p=sampled[i]
            key=waypoint.get(i)
            ident=f"grid/{key}" if key is not None else f"{name}/{i}"
            vertices[ident]={"xyz":p.tolist()}
            labels.append(ident)
        for ia,ib,a,b in zip(chosen,chosen[1:],labels,labels[1:]):
            edges.append({"ends":[a,b],"route":name,"xyz":sampled[ia:ib+1].tolist()})
        report[name]={"grid_path":ids,"xyz":sampled.tolist(),"vertices":labels,
                      "selected_indices":chosen,"yaw_deg":np.degrees(yaw[chosen]).tolist(),
                      "length_m":float(np.linalg.norm(np.diff(sampled,axis=0),axis=1).sum()),
                      "revisited_grid_points":len(ids)-len(set(ids)),
                      "closed":ids[0]==ids[-1],
                      "unique_grid_edges":len({tuple(sorted(x)) for x in zip(ids,ids[1:])})}
    return report,vertices,edges


def supported_cells(network):
    """Показать ячейки с четырьмя проверенными сторонами."""
    at_xy=defaultdict(list)
    for k in network.ids:
        i,j,_=map(int,k.split(","))
        at_xy[i,j].append(k)
    faces=[]
    id_to_idx={k:i for i,k in enumerate(network.ids)}
    for (i,j),starts in at_xy.items():
        for a in starts:
            for b in at_xy.get((i+1,j),[]):
                if (a,b) not in network.edges:
                    continue
                for c in at_xy.get((i+1,j+1),[]):
                    for d in at_xy.get((i,j+1),[]):
                        if all(pair in network.edges for pair in ((b,c),(c,d),(d,a))):
                            q=[id_to_idx[k] for k in (a,b,c,d)]
                            faces.extend([[q[0],q[1],q[2]],[q[0],q[2],q[3]]])
    return faces


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=HERE/"routes.json")
    parser.add_argument("--output",type=Path,default=OUTPUT/"dust2-routes.rrd")
    args=parser.parse_args()
    args.output=args.output.resolve()
    spec=read(args.config)
    connected=OUTPUT/"grid-connected.json"
    new=read(connected if connected.is_file() else OUTPUT/"grid.json")
    old=read(LAB/".lab/dust2/global-audit-connected.json")
    network=Network(new)
    control=Network(old)
    survey=read(LAB/".lab/dust2/global-survey/simulation/survey.json")
    known={k:v["xyz_m"] for k,v in survey["nodes"].items()}
    surroundings=read(OUTPUT/"diagnostics.json")
    notes={}
    candidates={}
    shown={}
    for i,ids in enumerate(network.survey(spec["automatic_routes"]),1):
        candidates[f"Обследование {i}"]=ids
    for case in [*spec["cases"],*spec["routes"]]:
        name=case["id"]
        coords=[known[p] if isinstance(p,str) else p for p in case["via"]]
        ids=[network.snap(p,spec["snap_m"]) for p in coords]
        ids_old=[control.snap(p,spec["snap_m"]) for p in coords]
        path=network.through(ids)
        prior=control.through(ids_old)
        notes[name]={"controls":coords,"snapped_ids":ids,"snap_offsets_m":[
            None if key is None else float(np.linalg.norm(network.positions[key]-p)) for p,key in zip(coords,ids)],
            "control_connected":prior is not None,"path":path}
        if path is not None:
            shown[name]=path
            if case in spec["routes"]:
                candidates[name]=path
    report,vertices,edges=routes_and_nodes(network,candidates,spec)
    xyz=network.xyz
    center=(xyz.min(axis=0)+xyz.max(axis=0))/2
    top=eye(center,[0,-.01,172])
    oblique=eye(center,[10,-90,145])
    surface=["+ /world/map","+ /world/free/**"]
    routes=["+ /world/map","+ /world/routes/**","+ /world/vertices/**"]
    graph_tab=bp.GraphView(name="Схема вершин",origin="/graph")
    details=[]
    for i,case in enumerate([*spec["cases"],*spec["routes"]]):
        name=case["id"]
        origin=f"/world/cases/{i}"
        path=f"/cases/{i}"
        c=np.array(notes[name]["controls"])
        details.append(bp.Horizontal(bp.Tabs(spatial("Облёт",[f"+ {origin}/**",*surface],
                         eye(c.mean(axis=0),[3,-13,max(13,np.ptp(c,axis=0).max())])),
                         spatial("Траектория без перекрывающих крыш",[f"+ {origin}/**","+ /world/free/new"],
                         eye(c.mean(axis=0),[3,-13,max(13,np.ptp(c,axis=0).max())])),
                         spatial("Коллизии в точках отказа",[f"+ {origin}/**"],
                                 eye(c.mean(axis=0),[3,-13,max(13,np.ptp(c,axis=0).max())]))),
                         bp.Vertical(bp.TextDocumentView(name="Проверка",origin=path+"/text"),
                                     bp.Spatial2DView(name="Профиль хорды · путь и Z, м",origin=path+"/profile")),
                         name=name,column_shares=[1.8,1]))
    overview=bp.Horizontal(bp.Tabs(spatial("Сверху",surface,top),spatial("Уровни",surface,oblique),
                                   spatial("Исходный габарит",["+ /world/map","+ /world/control"],top)),
                           bp.TextDocumentView(name="Легенда",origin="/notes/space"),name="Доступное пространство",
                           column_shares=[3,1])
    route_slots=[spatial("Все проезды и камеры",routes,top),graph_tab]
    for i,(name,record) in enumerate(report.items()):
        points=np.asarray(record["xyz"])
        target=(points.min(axis=0)+points.max(axis=0))/2
        altitude=max(24,float(np.ptp(points,axis=0).max())*1.35)
        route_slots.append(spatial(name,["+ /world/map",f"+ /world/routes/{i}",
                                       f"+ /world/vertices/{i}/**"],eye(target,[0,-.01,altitude])))
    route_panel=bp.Horizontal(bp.Tabs(*route_slots),bp.TextDocumentView(name="Длины проездов",origin="/notes/routes"),
                              column_shares=[3,1],name="Маршруты")
    plan=bp.Blueprint(bp.Tabs(overview,route_panel,
                                bp.Tabs(*details,name="Переходы")),
                      bp.TimePanel(state="hidden"),auto_layout=False,auto_views=False)
    rr.init("visual-localization.dust2-routes",strict=True)
    rr.save(args.output,default_blueprint=plan)
    rr.log("/world",rr.ViewCoordinates.RFU,static=True)
    rr.log("/world/map",rr.Transform3D(mat3x3=GLTF_TO_WORLD),rr.Asset3D(path=LAB/".lab/rerun/dust2-textured-lite.glb"),
           static=True)
    # Отдельные отметки сертифицированных центров. Цвет зависит от высоты.
    t=np.clip((xyz[:,2]+5)/10,0,1)
    rgb=np.column_stack((52+170*t,165+24*t,228-123*t)).astype(np.uint8)
    faces=supported_cells(network)
    if faces:
        rr.log("/world/free/cells",rr.Mesh3D(vertex_positions=xyz+[0,0,.065],
               triangle_indices=faces,albedo_factor=(112,178,177)),static=True)
    rr.log("/world/free/new",rr.Points3D(xyz+[0,0,.13],colors=rgb,radii=.21),static=True)
    rr.log("/world/free/links",rr.LineStrips3D([np.asarray(e["xyz"])+[0,0,.10] for e in new["edges"]],
                                               colors=(83,148,150),radii=.036),static=True)
    rr.log("/world/control",rr.Points3D(control.xyz+[0,0,.13],colors=(193,128,56),radii=.23),static=True)
    legend=(f"{len(network.ids)} проверенных центров · {len(new['edges'])} элементарных переходов.\n\n"
            "Цвет точек кодирует высоту от синего к жёлтому. Между густо расположенными центрами "
            "сохранены переходы, включая боковые варианты. Бирюзовая заливка обозначает ячейки с четырьмя проверенными сторонами. Границы остаются дискретной "
            "выборкой. Профиль корпуса 0,326 м + запас 0,10 м. Во вкладке контроля — прежний профиль 0,60 м + 0,10 м.")
    rr.log("/notes/space",rr.TextDocument(legend),static=True)
    table=["| Маршрут | Длина, м | Повторные точки |", "|---|---:|---:|"]
    table.extend(f"| {k} | {r['length_m']:.1f} | {r['revisited_grid_points']} |" for k,r in report.items())
    rr.log("/notes/routes",rr.TextDocument("\n".join(table),media_type=rr.MediaType.MARKDOWN),static=True)
    for i,(name,route) in enumerate(report.items()):
        p=np.asarray(route["xyz"])
        color=COLORS[i%len(COLORS)]
        rr.log(f"/world/routes/{i}",rr.LineStrips3D([p+[0,0,.26]],colors=color,radii=.10),static=True)
        q=p[route["selected_indices"]]+[0,0,.55]
        yaw=np.radians(route["yaw_deg"])
        rr.log(f"/world/vertices/{i}",rr.Points3D(q,colors=color,radii=.16),static=True)
        rr.log(f"/world/vertices/{i}/yaw",rr.Arrows3D(origins=q,vectors=np.column_stack(
            (.63*np.cos(yaw),.63*np.sin(yaw),np.zeros(len(yaw)))),colors=color,radii=.035),static=True)
    graph("/graph",{k:k for k in vertices},np.array([v["xyz"][:2] for v in vertices.values()])*20,
           [tuple(row["ends"]) for row in edges],[(57,129,166)]*len(vertices))
    by_case=defaultdict(list)
    for r in surroundings:
        by_case[r["id"]].append(r)
    for i,(name,note) in enumerate(notes.items()):
        origin=f"/world/cases/{i}"
        path=f"/cases/{i}"
        c=np.asarray(note["controls"])
        rr.log(f"{origin}/controls",rr.Points3D(c+[0,0,.45],colors=(224,150,55),radii=.25),static=True)
        if name in shown:
            p=join(network,shown[name])
            rr.log(f"{origin}/valid",rr.LineStrips3D([p+[0,0,.3]],colors=(27,160,103),radii=.13),static=True)
            route_text=f"Путь по решётке: {np.linalg.norm(np.diff(p,axis=0),axis=1).sum():.1f} м."
        else:
            route_text="Путь по решётке не найден."
        text=[f"**{name}**",route_text,
              "Привязка направляющих точек, м: "+", ".join("нет" if x is None else f"{x:.2f}"
                                                          for x in note["snap_offsets_m"])]
        profiles=[]
        measured_profiles=[]
        for j,r in enumerate(by_case[name]):
            chord=np.asarray(r["chord"])
            color=(39,153,119) if r["reason"]=="passed" else (196,76,45)
            rr.log(f"{origin}/chord/{j}",rr.LineStrips3D([chord+[0,0,.19]],colors=color,radii=.076),static=True)
            rr.log(f"{origin}/point/{j}",rr.Points3D([np.asarray(r["xyz"])+[0,0,.25]],colors=color,radii=.21),static=True)
            if "bounds_m" in r:
                lo,hi=np.asarray(r["bounds_m"])
                rr.log(f"{origin}/body/{j}",rr.Boxes3D(centers=[(lo+hi)/2],half_sizes=[(hi-lo)/2],colors=color),static=True)
            details_text=", ".join(f"{key}={r[key]:.3f}" for key in ("slope_deg","roughness_m","delta_m","guide_delta_m")
                                    if r.get(key) is not None)
            text.append(r["source"].capitalize()+": "+REASONS.get(r["reason"],r["reason"])+
                        (". "+details_text if details_text else "."))
            for key,mesh in r.get("local_mesh",{}).items():
                rr.log(f"{origin}/mesh/{j}/{key}",rr.Mesh3D(vertex_positions=mesh["vertices"],
                       triangle_indices=mesh["faces"],albedo_factor=(178,172,146) if key=="visible" else (104,151,183)),
                       static=True)
            dist=np.r_[0,np.cumsum(np.linalg.norm(np.diff(chord[:,:2],axis=0),axis=1))]
            profiles.append(np.column_stack((dist,-chord[:,2])))
            measured_profiles.extend((x,-z) for x,z in zip(dist,r["profile_z"]) if z is not None)
        if profiles:
            rr.log(f"{path}/profile/expected",rr.LineStrips2D(profiles,colors=(89,136,172),radii=.022),static=True)
        if measured_profiles:
            rr.log(f"{path}/profile/actual",rr.Points2D(measured_profiles,colors=(218,135,62),radii=.039),static=True)
        rr.log(f"{path}/text",rr.TextDocument("\n\n".join(text),media_type=rr.MediaType.MARKDOWN),static=True)
    rr.get_data_recording().flush()
    write_json(args.output.with_suffix(".json"),{"routes":report,"vertices":vertices,"edges":edges,
               "cases":notes,"profiles":[{k:v for k,v in row.items() if k!="local_mesh"} for row in surroundings],"grid_counts":[len(network.ids),len(new["edges"])],
               "cells_with_four_verified_sides":len(faces)//2,
               "thresholds":{"distance_m":spec["distance_m"],"yaw_deg":spec["yaw_deg"]}})
    print(len(report),len(vertices),len(edges),args.output)


if __name__=="__main__":
    main()
