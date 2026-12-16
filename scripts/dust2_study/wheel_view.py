"""Measure connectivity and record the global map."""
from paths import BASE, LAB, OUT
from combine import Network, labels, read, write_json
from plan import join
from display import top, scene, color, lines, MAP, with_notes, GLTF_TO_WORLD
from collections import Counter, defaultdict
import numpy as np
import rerun as rr
import rerun.blueprint as bp


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--variant",choices=["wheel","dust-only","local"],default="wheel")
    mode=parser.parse_args().variant
    data=read(OUT/("wheel-linked.json" if mode=="wheel" else f"wheel-{mode}.json"))
    net=Network(data)
    groups=labels(net)
    ids=Counter(groups.values()).most_common()
    order={g:i for i,(g,n) in enumerate(ids)}
    survey=read(LAB/".lab/dust2/global-survey/simulation/survey.json")["nodes"]
    nodes={k:net.snap(v["xyz_m"],.05) for k,v in survey.items()}
    clusters=defaultdict(list)
    for k,v in nodes.items():
        clusters[order[groups[v]] if v else -1].append(k)
    print(len(net.ids),len(data["edges"]),len(ids),ids[:8],dict(clusters),flush=True)
    distances=[]
    for a,u in nodes.items():
        if not u:
            continue
        dist,parents=net.search(u)
        for b,v in nodes.items():
            if a<b and v in dist and survey[a]["area"]!=survey[b]["area"]:
                distances.append((dist[v],a,b))
    routes=[]
    used=set()
    area_pairs=set()
    for length,a,b in sorted(distances,reverse=True):
        pair=tuple(sorted((survey[a]["area"],survey[b]["area"])))
        if pair in area_pairs or a in used or b in used:
            continue
        path=net.through([nodes[a],nodes[b]])
        xyz=join(net,path)
        routes.append(dict(name=a+"–"+b,length=length,ids=path,xyz=xyz.tolist()))
        area_pairs.add(pair)
        used.update((a,b))
        if len(routes)==5:
            break
    print([(r["name"],r["length"]) for r in routes],flush=True)
    write_json(OUT/f"{mode}-report.json",dict(clusters=dict(clusters),sizes=ids,routes=routes))
    rr.init("dust2."+mode,strict=True)
    rr.log("/world",rr.ViewCoordinates.RFU,static=True)
    rr.log(MAP,rr.Transform3D(mat3x3=GLTF_TO_WORLD),rr.Asset3D(path=LAB/".lab/rerun/dust2-textured-lite.glb"),static=True)
    parts=defaultdict(list)
    for e in data["edges"]:
        parts[order[groups[e["ends"][0]]]].append(e["xyz"])
    for i,paths in parts.items():
        lines(f"/world/roads/C{i+1}",paths,color(i),.055)
    rr.log("/world/nodes",rr.Points3D([np.array(v["xyz_m"])+[0,0,.32] for v in survey.values()],
           labels=list(nodes),show_labels=True,radii=.21,colors=[color(order[groups[k]]) if k else (130,130,130) for k in nodes.values()]),static=True)
    camera=top([24,16,0],159)
    views=[scene("Dust II",[MAP,"/world/roads/**","/world/nodes","/world/local/**"],camera)]
    details=[]
    for patch in data["edges"]:
        if "zone" not in patch:
            continue
        root="/world/local/"+patch["zone"]
        p=np.array(patch["xyz"])
        title=patch["zone"]
        if "ramp" in patch:
            title+=" · пандус"
            rr.log(root+"/surface",rr.Mesh3D(vertex_positions=patch["ramp"],
                   triangle_indices=[[0,2,1],[1,2,3],[2,4,3],[3,4,5]],
                   vertex_colors=[(230,160,52)]*6),static=True)
        lines(root+"/crossing",[p],(255,118,20),.075)
        details.append(scene(title,[MAP,"/world/roads/**",root+"/**"],top(p.mean(0),8)))
    if details:
        views.append(bp.Tabs(*details,name="Исправления · прежние ID"))
    table=["| Группа | Центры | Узлы |","|---|---:|---|"]
    for i,(_,n) in enumerate(ids):
        if n>=50 or i in clusters:
            table.append(f"| C{i+1} | {n} | {', '.join(clusters.get(i,[]))} |")
    views.append(with_notes("Связность",scene("Группы",["/world/roads/**","/world/nodes"],camera),"\n".join(table)))
    tabs=[]
    for i,r in enumerate(routes):
        root=f"/world/trips/R{i}"
        lines(root,[r["xyz"]],color(i+1),.16)
        p=np.array(r["xyz"])
        rr.log(root+"/ends",rr.Points3D(p[[0,-1]]+[0,0,.35],labels=r["name"].split("–"),show_labels=True,radii=.3),static=True)
        tabs.append(scene(f"{r['name']} · {r['length']:.1f} м",[MAP,root+"/**"],top((p.min(0)+p.max(0))/2,np.ptp(p,axis=0).max()*1.5)))
    views.append(bp.Tabs(scene("Обзор",[MAP,"/world/trips/**"],camera),*tabs,name="Маршруты"))
    names={"step":"Ступень или скачок высоты","guide":"Высота NavMesh","support":"Потеря опоры",
           "face":"Крутая грань","rough":"Неровность","slope":"Уклон плоскости",
           "physical":"Физический меш","visual":"Видимый меш","entity":"Объект","visible_floor":"Видимый пол"}
    issues=[]
    for i,reason in enumerate(sorted(set(r[0] for r in data["rejected"]))):
        points=[r[1:] for r in data["rejected"] if r[0]==reason]
        rr.log("/world/issues/"+reason,rr.Points3D(points,radii=.09,colors=color(i+1)),static=True)
        issues.append(scene(names[reason],["/world/issues/"+reason,"/world/roads/**"],camera))
    views.append(bp.Tabs(*issues,name="Причины разрывов" if mode=="wheel" else "Отказы до исправлений"))
    rr.save(OUT/f"dust2-{mode}.rrd",default_blueprint=bp.Blueprint(bp.Tabs(*views),bp.TimePanel(state="hidden"),auto_layout=False,auto_views=False))
    rr.get_data_recording().flush()


if __name__=="__main__":
    main()
