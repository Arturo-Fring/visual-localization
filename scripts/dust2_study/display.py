"""Итоговый стенд Dust II для Rerun 0.32."""
from paths import BASE, DATA, OUT, LAB, HERE
from combine import Network, labels, read
from plan import join
from lab_rerun_dust2_topology import GLTF_TO_WORLD, eye, spatial
import colorsys
import numpy as np
import rerun as rr
import rerun.blueprint as bp

MAP="/world/map"
BLUE=(55,125,179)
GREEN=(13,181,125)
RED=(225,68,55)
AMBER=(243,163,44)


def color(i):
    return tuple(int(255*v) for v in colorsys.hsv_to_rgb((.58+i*.618034)%1,.76,.82))


def top(center,height):
    return bp.EyeControls3D(position=np.asarray(center)+[0,0,height],look_target=center,eye_up=[0,1,0])


def scene(name,paths,camera):
    return spatial(name,["+ "+p for p in paths],camera)


def lines(path,paths,rgb,radius=.07):
    rr.log(path,rr.LineStrips3D([np.asarray(p)+[0,0,.15] for p in paths],
                               colors=rgb,radii=radius),static=True)


def notes(name,body):
    root="/notes/"+name.replace(" ","_")
    rr.log(root,rr.TextDocument(body,media_type=rr.MediaType.MARKDOWN),static=True)
    return bp.TextDocumentView(name="Показатели",origin=root)


def with_notes(name,view,body):
    return bp.Horizontal(view,notes(name,body),column_shares=[3.6,1.3],name=name)


def surface(root,cells,colors):
    vertices=np.array([c["xyz"] for c in cells]).reshape(-1,3)+[0,0,.11]
    faces=np.arange(len(vertices)).reshape(-1,4)[:,[0,1,2,0,2,3]].reshape(-1,3)
    rr.log(root,rr.Mesh3D(vertex_positions=vertices,triangle_indices=faces,
                          vertex_colors=np.repeat(colors,4,axis=0).astype(np.uint8)),static=True)


def maps(data,net,camera):
    groups=labels(net)
    components=data["components"]
    index={c["group"]:i for i,c in enumerate(components)}
    cells=data["cells"]
    for name,new,rgb in (("old",False,BLUE),("gain",True,GREEN)):
        subset=[c for c in cells if c["new"]==new]
        surface("/world/"+name,subset,[rgb]*len(subset))
    surface("/world/groups/fill",cells,[color(index[c["group"]]) for c in cells])
    segments={c["group"]:[] for c in components}
    for (a,b),p in net.edges.items():
        if a<b:
            segments[groups[a]].append(p)
    for i,c in enumerate(components):
        seg=segments[c["group"]]
        if seg:
            lines(f"/world/groups/C{i+1:02}",seg,color(i),.028)
    major=[c for c in components if c["area"]>=20 or c["nodes"]]
    centers=[]
    table=["| ID | м² | Узлы |","|---|---:|---:|"]
    for c in major:
        points=np.array([p for k,p in net.positions.items() if groups[k]==c["group"]])
        centers.append(points[np.linalg.norm(points-points.mean(0),axis=1).argmin()]+[0,0,.6])
        table.append(f"| C{index[c['group']]+1:02} | {c['area']:.1f} | {len(c['nodes'])} |")
    rr.log("/world/groups/ids",rr.Points3D(centers,labels=[f"C{index[c['group']]+1:02}" for c in major],
           show_labels=True,colors=[color(index[c['group']]) for c in major],radii=.34),static=True)
    gained=[c for c in cells if c["reachable"] and not c["prior_access"]]
    linked=sum(not c["new"] for c in gained)*.325**2
    surface("/world/reachable",gained,[GREEN if c["new"] else AMBER for c in gained])
    both=["/world/old","/world/gain"]
    comparison=bp.Horizontal(scene(f"Исходная · {data['previous']:.1f} м²",[MAP,both[0]],camera),
                             scene(f"Уточнённая · {data['previous']+data['added']:.1f} м²",[MAP,*both],camera),
                             column_shares=[1,1],name="До и после")
    for key,source in (("original",read(BASE/"grid-connected.json")),("refined",read(DATA/"grid-refined.json"))):
        lines("/world/network/"+key,[e["xyz"] for e in source["edges"]],BLUE,.038)
    network=bp.Horizontal(scene("Исходные рёбра",["/world/network/original"],camera),
                          scene("Итоговые рёбра",["/world/network/refined"],camera),name="Проверенные линии")
    delta=with_notes("Покрытие",bp.Tabs(scene("Разность",both,camera),scene("Прирост от 28 узлов",["/world/reachable"],camera),network,scene("Только прирост",[both[1]],camera),
             scene("На карте",[MAP,*both],camera)),
             f"## +{data['added']:.2f} м²\n\nСиний — прежнее покрытие. Зелёный — новые замкнутые ячейки за его пределами. "
             "Та же площадь при дроблении учитывается один раз. "
             f"От контрольных узлов доступно дополнительно {len(gained)*.325**2:.2f} м². "
             f"Из них {linked:.2f} м² уже были нанесены на карту, но оставались изолированными (оранжевый).\n\nОценка по проекции XY с раздельным учётом этажей. "
             "Проверены стороны ячеек. Доступность каждой внутренней точки требует отдельной проверки.")
    groups_view=with_notes("Компоненты",bp.Tabs(scene("Сверху",["/world/groups/**"],camera),
                scene("Текстуры",[MAP,"/world/groups/**"],camera)),
                "## 81 компонента · 28 узлов в 9 группах\n\nОт 20 м² или с контрольными узлами.\n\n"+"\n".join(table))
    return comparison,delta,groups_view


def routes(camera):
    rows=["| Путь | Сетка, м | Итог, м | Диагонали |","|---|---:|---:|---:|"]
    tabs=[]
    for i,r in enumerate(read(OUT/"routes.json"),1):
        p=np.array(r["smooth"])
        root=f"/world/routes/R{i}"
        lines(root+"/raw",[r["xyz"]],AMBER,.042)
        lines(root+"/checked",[p],color(i),.093)
        rr.log(root+"/ends",rr.Points3D(p[[0,-1]]+[0,0,.3],labels=[f"R{i} старт","Финиш"],
               show_labels=True,radii=.21,colors=color(i)),static=True)
        rows.append(f"| R{i} | {r['raw_length']:.2f} | {r['length']:.2f} | {r['diagonal']} |")
        tabs.append(scene(f"R{i}",[MAP,root+"/**"],top((p.max(0)+p.min(0))/2,max(12,np.ptp(p,axis=0).max()*1.45))))
    return with_notes("Проезды",bp.Tabs(scene("Все",[MAP,*[f"/world/routes/R{j}/{part}" for j in range(1,len(tabs)+1) for part in ("checked","ends")]],camera),*tabs),
                      "## После проверки коллизий\n\n"+"\n".join(rows)+"\n\nОранжевая линия показывает исходный путь на уточнённой сетке.")


def bypass(net):
    before=Network(read(BASE/"grid-connected.json"))
    old=labels(before)
    tabs=[]
    for i,c in enumerate(read(OUT/"coverage.json")["components"]):
        if c["old_groups"]<2:
            continue
        reached,_=net.search(c["group"])
        a,b=sorted({old[k] for k in reached if k in old})
        left=[k for k in reached if old.get(k)==a]
        right=[k for k in reached if old.get(k)==b]
        u,v=min(((u,v) for u in left for v in right),key=lambda pair:np.linalg.norm(
                net.positions[pair[0]]-net.positions[pair[1]]))
        p=join(net,net.through([u,v]))
        root=f"/world/links/C{i+1:02}"
        for g,rgb in [(a,BLUE),(b,AMBER)]:
            lines(root+"/"+g,[xyz for (s,t),xyz in before.edges.items() if s<t and old[s]==g],rgb,.045)
        lines(root+"/new",[p],GREEN,.11)
        length=np.linalg.norm(np.diff(p,axis=0),axis=1).sum()
        print(root,len(left),len(right),length,p[0],p[-1])
        tabs.append(scene(f"C{i+1:02} · {len(left)} + {len(right)} · {length:.2f} м",[MAP,root+"/**"],
                          top(p.mean(0),max(10,np.ptp(p,axis=0).max()*1.9))))
    for i,r in enumerate(read(OUT/"detours.json")):
        root=f"/world/detours/{i}"
        lines(root+"/old",[r["old"]],AMBER,.048)
        lines(root+"/new",[r["xyz"]],GREEN,.075)
        rr.log(root+"/mask",rr.Ellipsoids3D(centers=[r["center"]],half_sizes=[[r["radius"]]*3],
               colors=[(231,66,54,75)]),static=True)
        tabs.append(scene(r["name"],[MAP,root+"/**"],eye(r["center"],[0,-3,6])))
    return with_notes("Новые пути",bp.Tabs(*tabs),
        "## Слияния\n\nСиние и оранжевые линии принадлежали разным компонентам. Зелёный путь соединяет их. "
        "В заголовках указаны размеры прежних групп в вершинах.\n\n## Локальные обходы\n\n"
        "Красная сфера радиусом 0,68 м обозначает условно исключённые положения центра. "
        "Оранжевый путь пересекает её. Зелёный обходит её на проверенных рёбрах. "
        "На прежней сетке при том же исключении путь между этими точками отсутствовал.")


def failures():
    cases=[]
    targets=[("t_path","Дорожка T Spawn",[-14.02,36.33],"visual_collision"),
             ("b_doors","Двери B",[56.18,33.86],"physical_collision"),
             ("mid_down","Спуск Mid",[-19.87,12.93],"surface_slope"),
             ("t_tunnels","Спуск в тёмку",[-1.724,40.934],"slope"),
             ("a_barrels","Бочки A",[68.205,-23.08],"roughness")]
    for file,title,xy,reason in targets:
        window=read(DATA/(file+".json"))["windows"][0]
        run=next(r for r in window["runs"] if r["id"]=="supplement")
        row=min((r for r in run["rejected"] if r["reason"]==reason and "ends_xyz" in r),
                key=lambda r:np.linalg.norm(np.array(r["xyz"][:2])-xy))
        cases.append((title,row["ends_xyz"],row["xyz"],reason,row["detail"]))
    for d in read(BASE/"diagnostics.json"):
        if d["source"]!="края компонент" or d["id"] not in ("G17–G05","G07–N10","G13–G12","G30–G18"):
            continue
        center=np.array(d["xyz"])
        reason="roughness"
        if d["reason"]=="floor_missing_or_steep":
            reason="surface_slope"
            # Старый журнал записывал смещённый луч вместо центра.
            offsets=np.array([[x,y] for x in (-.426,0,.426) for y in (-.426,0,.426)])
            chord=np.asarray(d["chord"])
            distances=np.linalg.norm(chord[:,None,:2]+offsets-center[:2],axis=2)
            j,k=np.unravel_index(distances.argmin(),distances.shape)
            assert distances[j,k]<1e-5
            d["probe_xyz"]=center.tolist()
            center[:2]=chord[j,:2]
        elif d["slope_deg"]>8:
            reason="slope"
        cases.append((d["id"],d["chord"],center,reason,d))
    return cases


def diagnostics():
    titles=dict(surface_slope="Наклон грани",slope="Уклон плоскости",roughness="Неровность",
                physical_collision="Коллизия с физическим мешем",visual_collision="Коллизия с видимым мешем")
    tabs=[]
    for i,(name,path,center,reason,detail) in enumerate(failures()):
        root=f"/world/problems/P{i}"
        center=np.array(center)
        center[2]=detail.get("physical_z_m",center[2])
        lines(root+"/attempt",[path],AMBER,.046)
        rr.log(root+"/body",rr.Boxes3D(centers=[center+[0,0,.3475]],half_sizes=[[.426,.426,.3025]],
               colors=BLUE),static=True)
        probe=detail.get("probe_xyz",center)
        rr.log(root+"/stop",rr.Points3D([np.asarray(probe)+[0,0,.08]],colors=RED,radii=.09),static=True)
        report=[f"## {titles[reason]}",f"XYZ пробы центра, м  {center[0]:.2f}, {center[1]:.2f}, {center[2]:.2f}"]
        if detail.get("slope_deg") is not None:
            report.append(f"Наклон {detail['slope_deg']:.2f}° · предел 8°")
        if "roughness_m" in detail:
            report.append(f"Остаток {1000*detail['roughness_m']:.1f} мм · предел 25 мм")
        if "guide_delta_m" in detail:
            report.append(f"Расхождение высот {1000*detail['guide_delta_m']:.1f} мм")
        report.append("Синий каркас — габарит 0,852 × 0,852 м на высоте подсказки или физического центра. "
                      "Оранжевая линия — проверяемая хорда. Красный маркер — отказ или луч опоры.")
        tabs.append(with_notes(name,scene("Геометрия",[MAP,root+"/**"],eye(center,[2,-3,3])),
                               "\n\n".join(report)))
    return bp.Tabs(*tabs,name="Причины отказа")


def main():
    rr.init("dust2.traversability.summary",strict=True)
    rr.log("/world",rr.ViewCoordinates.RFU,static=True)
    rr.log(MAP,rr.Transform3D(mat3x3=GLTF_TO_WORLD),rr.Asset3D(path=LAB/".lab/rerun/dust2-textured-lite.glb"),static=True)
    net=Network(read(DATA/"grid-refined.json"))
    camera=top([24,16,0],165)
    tabs=bp.Tabs(*maps(read(OUT/"coverage.json"),net,camera),bypass(net),routes(camera),diagnostics())
    rr.save(OUT/"dust2-study.rrd",default_blueprint=bp.Blueprint(tabs,bp.TimePanel(state="hidden"),
            auto_layout=False,auto_views=False))
    rr.get_data_recording().flush()


if __name__=="__main__":
    main()
