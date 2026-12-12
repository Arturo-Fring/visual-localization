"""Наполненная RGB-D карта в рабочей области Dust II."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as bp

from lab_rerun_dust2_global import COLORS, map_views, matrix_image
from lab_rerun_dust2_places import build_details
from lab_rerun_dust2_topology import ROOT, eye, log_camera, observations, read, spatial

MAP = ["+ /world/map","+ /world/network/nodes/**"]
RELATIONS = {
    "distance":("Близость",(122,192,241)),
    "geometry":("Видимые поверхности",(110,232,174)),
    "visual":("Визуальная схожесть",(243,157,212)),
}
REASONS = {
    "floor_missing_or_steep":"Нет опоры или уклон грани превышает 8°",
    "floor_slope_step_or_nav_mismatch":"Уклон, неровность опоры или высота пола вне допуска",
    "longitudinal_step":"Чрезмерный перепад между соседними отсчётами",
    "physical_intersection":"Корпус пересекает физическую поверхность",
    "visual_floor_disagreement":"Видимый пол расходится с физической опорой",
    "visual_intersection":"Корпус пересекает видимую поверхность",
    "contained_physical_obstacle":"Физическая геометрия внутри объёма шасси",
    "endpoint_mismatch":"Проверенный отрезок не стыкуется с концом маршрута",
    "candidate_passed":"Подтверждённый кандидат",
}


def relation_pairs(values, count, minimum=-np.inf, nearest=False):
    """Отобрать читаемый подграф из полной матрицы."""
    pairs = set()
    for i,series in enumerate(values):
        order = np.argsort(series if nearest else -series)
        accepted = [int(j) for j in order if j!=i and np.isfinite(series[j]) and
                    (series[j]<=minimum if nearest else series[j]>=minimum)]
        pairs.update(tuple(sorted((i,j))) for j in accepted[:count])
    return sorted(pairs)


def layers(nodes, matrices):
    """Показать каждый тип связи отдельно поверх карты с общей легендой."""
    xyz=np.asarray([node["xyz_m"] for node in nodes.values()])
    center=(xyz.min(axis=0)+xyz.max(axis=0))/2
    controls=eye(center,[0,-.01,165])
    geometry=matrices["v0.18_r15"]
    pairs={
        "distance":relation_pairs(matrices["distance"],4,10,nearest=True),
        "geometry":relation_pairs(geometry,3,.025),
        "visual":relation_pairs(matrices["visual"],1),
    }
    tabs=[spatial("Физические переходы",MAP+["+ /world/network/edges","+ /world/network/edge_highlight"],controls)]
    for key,edges in pairs.items():
        name,color=RELATIONS[key]
        path=f"/world/relations/{key}"
        rr.log(path,rr.LineStrips3D([[xyz[i]+[0,0,1.3],xyz[j]+[0,0,1.3]] for i,j in edges],
                                   colors=color,radii=.13),static=True)
        tabs.append(spatial(name,MAP+[f"+ {path}"],controls))
    rr.log("/info/relations",rr.TextDocument(
        "Физический граф показывает проверенные ломаные проезда.\n\n"
        "Голубые линии · до четырёх ближайших центров в пределах 10 м.\n\n"
        "Зелёные · до трёх пар на узел с Jaccard ≥ 2,5%, воксель 0,18 м, Z ≤ 15 м.\n\n"
        "Розовые · ближайший сосед по RGB-дескриптору каждого узла. "
        "Прямые линии наблюдений и расстояний служат для сравнения пар.",
        media_type=rr.MediaType.MARKDOWN),static=True)
    return bp.Horizontal(bp.Tabs(*tabs),bp.TextDocumentView(name="Легенда",origin="/info/relations"),
                         name="Слои связей",column_shares=[3,1])


def matrix_views(ids,m,summary):
    """Сгруппировать матрицы и объяснить чувствительность."""
    specs=(("distance","Расстояния, м"),("visual","EigenPlaces × 100"),("v0.18_r15","Геометрия, %"))
    panels=[]
    for key,label in specs:
        path=f"/survey/matrix/{key}"
        rr.log(path,rr.Image(matrix_image(ids,m[key],key!="distance")),static=True)
        panels.append(bp.Spatial2DView(name=label,origin=path))
    for key in summary["sensitivity"]:
        if key=="v0.18_r15":
            continue
        path=f"/survey/matrix/{key}"
        rr.log(path,rr.Image(matrix_image(ids,m[key],True)),static=True)
        panels.append(bp.Spatial2DView(name=key.replace("_"," · "),origin=path))
    table=["| Воксель / дальность | Пар с Jaccard > 0 | Медиана | Макс. отклонение от 0,18 м / 15 м |",
           "|---|---:|---:|---:|"]
    for k,row in summary["sensitivity"].items():
        median = "—" if row["median_jaccard"] is None else f"{row['median_jaccard']:.1%}"
        delta = "—" if row["max_abs_delta"] is None else f"{row['max_abs_delta']:.1%}"
        table.append(f"| {k} | {row['pairs_positive']} | {median} | {delta} |")
    rr.log("/info/matrix",rr.TextDocument(
        "Геометрия — Jaccard мировых вокселей наблюдаемой поверхности по истинным позам. "
        "Depth ограничен по оптической оси Z. RGB — симметричное среднее максимумов cosine по 8×8 "
        "парам ракурсов EigenPlaces. Шкала RGB показывает cosine × 100. "
        "Серые клетки геометрии означают отсутствие пригодных данных.\n\n"+"\n".join(table),
        media_type=rr.MediaType.MARKDOWN),static=True)
    return bp.Horizontal(bp.Tabs(*panels),bp.TextDocumentView(name="Определения и чувствительность",origin="/info/matrix"),
                         name="Матрицы",column_shares=[2.6,1.4])


def node_view(ident,node,frames,cal,summary,analysis):
    """Один узел, восемь направлений и эталонное RGB-облако."""
    path=f"/world/survey/{ident}"
    detail=f"/survey/nodes/{ident}"
    with np.load(analysis/f"{ident}.npz",allow_pickle=False) as cloud:
        rr.log(f"{path}/cloud",rr.Points3D(cloud["xyz"],colors=cloud["rgb"],radii=.038),static=True)
    for i,(name,rgb,transform,depth) in enumerate(frames):
        log_camera(f"{path}/cameras/{i}",cal,transform,static=True,scale=.24)
        rr.set_time("кадр",sequence=i+1)
        log_camera(f"{path}/active",cal,transform,scale=.36)
        rr.log(f"{path}/active/marker",rr.Points3D([[0,0,0]],colors=(254,171,69),radii=.085))
        rr.log(f"{detail}/rgb",rr.EncodedImage(path=rgb))
        rr.log(f"{detail}/depth",rr.DepthImage(depth,meter=1.,colormap="Viridis"))
        note=f"Ракурс {i*45}° · {name}"
        if name in summary["flagged"]:
            note+=" · Depth исключён из геометрических метрик"
        rr.log(f"{detail}/frame",rr.TextDocument(note))
    rr.reset_time()
    rr.log(f"{detail}/info",rr.TextDocument(
           f"{ident} · {node['label']} · {node['area']}\n\n"
           f"Опора XYZ {', '.join(f'{x:.2f}' for x in node['xyz_m'])} м. "
           f"Компонента {node['component']+1}. RGB {summary['rgb']}, проверенный Depth {summary['depth']}. "
           "Облако собрано по истинным позам в радиусе 8 м."),static=True)
    controls=eye(np.asarray(node["xyz_m"]),[3,-6,9])
    return bp.Horizontal(bp.Tabs(spatial("Эталонное облако",[f"+ {path}/**"],controls),
                                 spatial("Камеры в сцене",MAP+[f"+ {path}/cameras/**",f"+ {path}/active/**"],controls)),
                         bp.Vertical(bp.Spatial2DView(name="RGB",origin=f"{detail}/rgb"),
                                     bp.Spatial2DView(name="Depth",origin=f"{detail}/depth"),
                                     bp.TextDocumentView(name="Кадр",origin=f"{detail}/frame"),
                                     bp.TextDocumentView(name="Узел",origin=f"{detail}/info"),
                                     row_shares=[1,1,.20,.45]),name=f"{ident} {node['label']}",
                         column_shares=[1.6,1])


def pair_views(summary, matrices, frames, nodes, analysis):
    """Показать лучшие RGB-ракурсы и численные данные выбранных пар."""
    ids=summary["ids"]
    best=matrices["best_views"]
    categories=[]
    for category,title in (("near_different","Близкие и различные"),("far_similar","Дальние и похожие"),
                           ("common_surfaces","Общие поверхности")):
        tabs=[]
        for i,row in enumerate(summary["pairs"][category]):
            a,b=row["nodes"]
            x,y=best[ids.index(a),ids.index(b)]
            path=f"/survey/pairs/{category}/{i}"
            rr.log(f"{path}/first",rr.EncodedImage(path=frames[a][x][1]),static=True)
            rr.log(f"{path}/second",rr.EncodedImage(path=frames[b][y][1]),static=True)
            overlap = "нет Depth" if row["overlap"] is None else f"{row['overlap']:.1%}"
            details=(f"**{a} {nodes[a]['label']} ↔ {b} {nodes[b]['label']}**\n\n"
                     f"Расстояние {row['distance_m']:.2f} м · Jaccard {overlap} · "
                     f"схожесть {row['visual']:.3f}. Физическое ребро: "
                     f"{'есть' if row['physical_edge'] else 'отсутствует'}. "
                     f"Показана пара RGB с наибольшим cosine: {45*x}° и {45*y}°.")
            rr.log(f"{path}/info",rr.TextDocument(details,media_type=rr.MediaType.MARKDOWN),static=True)
            image_pair=bp.Horizontal(bp.Spatial2DView(name=a,origin=f"{path}/first"),
                                      bp.Spatial2DView(name=b,origin=f"{path}/second"),name="RGB-пара")
            compared=[image_pair]
            if category=="common_surfaces":
                with np.load(analysis/f"{a}.npz",allow_pickle=False) as ca, \
                     np.load(analysis/f"{b}.npz",allow_pickle=False) as cb:
                    keys=np.intersect1d(ca["keys_geometry"],cb["keys_geometry"],assume_unique=True)
                decoded=np.column_stack((keys>>28,(keys>>14)&16383,keys&16383))
                points=(decoded-8192+.5)*.18
                world=f"/world/pair_surfaces/{i}"
                if len(points):
                    rr.log(world,rr.Points3D(points,colors=(67,185,142),radii=.085),static=True)
                    compared.append(spatial("Общие воксели",[f"+ {world}"],
                                             eye(points.mean(axis=0),[4,-7,11])))
            tabs.append(bp.Vertical(bp.Tabs(*compared),
                                    bp.TextDocumentView(name="Характеристики пары",origin=f"{path}/info"),
                                    row_shares=[3,1],name=f"{a} ↔ {b}"))
        categories.append(bp.Tabs(*tabs,name=title))
    return bp.Tabs(*categories,name="Пары узлов")


def gaps(data):
    """Вывести точки отказа, вертикальный профиль и габарит препятствия."""
    representatives={}
    report=["| Причина отказа | Попытки |","|---|---:|"]
    for reason,n in sorted(data["counts"].items(),key=lambda item:-item[1]):
        report.append(f"| {REASONS.get(reason,reason)} | {n} |")
    for row in data["rows"]:
        representatives.setdefault(row["group"],row)
    views=[]
    rr.log("/info/gaps",rr.TextDocument("Короткие попытки между компонентами. Жёлто-красные линии показывают "
           "проверенные хорды и точки отказа.\n\n"+"\n".join(report),media_type=rr.MediaType.MARKDOWN),static=True)
    for index,row in representatives.items():
        path=f"/world/gaps/{index}"
        chord=np.asarray(row["chord_xyz"])
        rr.log(f"{path}/chord",rr.LineStrips3D([chord+[0,0,.32]],colors=(218,127,68),radii=.047),static=True)
        rr.log(f"{path}/stop",rr.Points3D([np.asarray(row["xyz"])+[0,0,.37]],colors=(195,51,60),radii=.17),static=True)
        if "bounds_m" in row:
            lo,hi=np.asarray(row["bounds_m"])
            rr.log(f"{path}/body",rr.Boxes3D(centers=[(lo+hi)/2],half_sizes=[(hi-lo)/2],
                   colors=(221,85,58)),static=True)
        detail=f"/survey/gaps/{index}"
        p=[x for x in row["profile_z_and_slope"] if x is not None]
        span=max(z for z,_ in p)-min(z for z,_ in p) if p else 0
        rr.log(f"{detail}/info",rr.TextDocument(
               f"**Разрыв {index+1}** · {row['length_m']:.2f} м\n\n"
               f"{REASONS.get(row['reason'],row['reason'])}. "
               f"Мировая точка отказа {', '.join(f'{x:.2f}' for x in row['xyz'])} м. "
               f"Перепад по обнаруженным пробам {span:.2f} м. "
               f"Пробы без поверхности: {len(row['profile_z_and_slope'])-len(p)}.",
               media_type=rr.MediaType.MARKDOWN),static=True)
        profiles=[[[i,cell[0]]] for i,cell in enumerate(row["profile_z_and_slope"]) if cell is not None]
        if profiles:
            rr.log(f"{detail}/profile",rr.Points2D([p[0] for p in profiles],colors=(219,140,83),radii=.05),static=True)
        views.append(bp.Horizontal(spatial("Хорда и точка отказа",MAP+[f"+ {path}/**"],
                                  eye(chord.mean(axis=0),[1,-4,6])),
                                  bp.Vertical(bp.TextDocumentView(name="Причина",origin=f"{detail}/info"),
                                              bp.Spatial2DView(name="Профиль пола · номер пробы / Z, м",
                                                               origin=f"{detail}/profile")),
                                  name=f"Разрыв {index+1}"))
    return bp.Tabs(bp.Horizontal(spatial("Все диагностические хорды",MAP+["+ /world/gaps/**"],
                                         eye([22,5,0],[0,-.01,165])),
                                  bp.TextDocumentView(name="Причины",origin="/info/gaps"),name="Обзор"),
                   *views,name="Разрывы")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--survey",type=Path,default=ROOT/".lab/dust2/global-survey")
    parser.add_argument("--analysis",type=Path,default=ROOT/".lab/dust2/global-survey-analysis")
    parser.add_argument("--diagnostics",type=Path,default=ROOT/".lab/dust2/global-gap-diagnostics.json")
    parser.add_argument("--view",type=int,default=0,help="Начальная вкладка для проверки")
    parser.add_argument("--output",type=Path,default=ROOT/".lab/rerun/dust2-survey.rrd")
    args=parser.parse_args()
    survey=read(args.survey/"simulation"/"survey.json")
    summary=read(args.analysis/"summary.json")
    nodes=survey["nodes"]
    if list(nodes)!=summary["ids"]:
        raise ValueError("Наборы узлов обследования и анализа различаются")
    cal=read(args.survey/"sensor"/"camera.json")
    application_id = f"visual-localization.dust2-survey.{args.view}"
    rr.init(application_id,strict=True)
    rr.log("/world",rr.ViewCoordinates.RFU,static=True)
    colors=dict(zip(dict.fromkeys(n["area"] for n in nodes.values()),COLORS))
    maps=map_views(nodes,survey["edges"],[colors[n["area"]] for n in nodes.values()])
    frames={}
    areas=defaultdict(list)
    for ident,row in survey["observations"].items():
        frames[ident]=observations(args.survey,row["role"],row["indices"],cal)
        node=nodes[ident]
        areas[node["area"]].append(node_view(ident,node,frames[ident],cal,summary["counts"][ident],args.analysis))
    nodes_tab=bp.Tabs(*(bp.Tabs(*views,name=area) for area,views in areas.items()),name="Наблюдения")
    with np.load(args.analysis/"matrices.npz",allow_pickle=False) as matrices:
        graph_tab=layers(nodes,matrices)
        matrix_tab=matrix_views(list(nodes),matrices,summary)
        pairs=pair_views(summary,matrices,frames,nodes,args.analysis)
    prior=ROOT/".lab/dust2/place-study"
    export=args.output.with_name(args.output.stem+"-place-clouds")
    export.mkdir(exist_ok=True,parents=True)
    prior_tabs,_=build_details(read(prior/"study.json"),prior,read(prior/"sensor"/"camera.json"),
                               export,comparison=True)
    blueprint=bp.Blueprint(bp.Tabs(maps,graph_tab,nodes_tab,matrix_tab,pairs,gaps(read(args.diagnostics)),
                                     bp.Tabs(*prior_tabs,name="Стратегии A–D"),active_tab=args.view),
                            bp.TimePanel(timeline="кадр",state="collapsed",play_state="paused"),
                            auto_layout=False,auto_views=False)
    blueprint.save(application_id,args.output.with_suffix(".rbl"))
    rr.save(args.output,default_blueprint=blueprint)
    rr.get_data_recording().flush()
    print(args.output)


if __name__=="__main__":
    main()
