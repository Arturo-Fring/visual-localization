"""Объединить автономные прогоны, сверить сертификаты и сравнить связность."""

from itertools import combinations
import json
import os
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from paths import BASE, CODE, DATA, HERE, LAB
from planner import Network
from uirs.research.lab import write_json


def read(path):
    """Загрузить локальный JSON."""
    return json.loads(path.read_text())


def labels(network):
    """Вернуть ID компоненты каждой вершины."""
    out={}
    for k in network.ids:
        if k not in out:
            reached,_=network.search(k)
            out.update((a,k) for a in reached)
    return out


def attach(baseline,windows):
    """Объединить вершины с совпадающими XYZ, без геометрических перемычек."""
    vertices=baseline["vertices"].copy()
    edges=baseline["edges"].copy()
    known={tuple(round(t,5) for t in p):k for k,p in vertices.items()}
    edge_ids={tuple(sorted(e["ends"])) for e in edges}
    transfers={}
    for window in windows:
        run=next(r for r in window["runs"] if r["id"]=="supplement")
        remap={}
        old=0
        active={ident for row in run["edges"] for ident in row["ends"]}
        for ident,xyz in run["vertices"].items():
            if ident not in active:
                continue
            key=tuple(round(t,5) for t in xyz)
            if key in known:
                old+=1
                remap[ident]=known[key]
            else:
                remap[ident]=f"{window['id']}/{ident}"
                known[key]=remap[ident]
                vertices[remap[ident]]=xyz
        added=0
        for row in run["edges"]:
            a,b=(remap[k] for k in row["ends"])
            key=tuple(sorted((a,b)))
            if a!=b and key not in edge_ids:
                edge_ids.add(key)
                edges.append({**row,"ends":[a,b],"window":window["id"]})
                added+=1
        transfers[window["id"]]={"matched_vertices":old,"new_edges":added}
    return {"vertices":vertices,"edges":edges},transfers


def compare(baseline,windows):
    """Сравнить достижимость узлов до и после добавления локальных сертификатов."""
    updated,transfers=attach(baseline,windows)
    origin=Network(baseline)
    final=Network(updated)
    c0,c1=labels(origin),labels(final)
    survey=read(LAB/".lab/dust2/global-survey/simulation/survey.json")
    nodes={k:origin.snap(p["xyz_m"],.05) for k,p in survey["nodes"].items()}
    targets=read(CODE/"scripts/dust2_routes/routes.json")["cases"]
    targets.extend({"id":f"{a}–{b}","via":[a,b]} for a,b in (("G24","G25"),("G13","G33")))
    pairs=[]
    for row in targets:
        a,b=row["via"]
        va,vb=nodes[a],nodes[b]
        old=va is not None and vb is not None and c0[va]==c0[vb]
        route=final.through([va,vb])
        length=None
        if route:
            length=float(sum(np.linalg.norm(np.diff(final.edges[a,b],axis=0),axis=1).sum()
                             for a,b in zip(route,route[1:])))
        pairs.append({"id":row["id"],"old":old,"new":length is not None,"path_length_m":length,
                      "path":None if route is None else np.concatenate(
                          [final.positions[route[0]][None],*(final.edges[a,b][1:] for a,b in zip(route,route[1:]))]).tolist()})
    changed=[]
    for a,b in combinations(nodes,2):
        u,v=nodes[a],nodes[b]
        if u is not None and v is not None and c0[u]!=c0[v] and c1[u]==c1[v]:
            changed.append([a,b])
    return {"baseline":[len(origin.ids),len(baseline["edges"]),len(set(c0.values()))],
            "updated":[len(final.ids),len(updated["edges"]),len(set(c1.values()))],
            "anchored_nodes":sum(k is not None for k in nodes.values()),
            "baseline_node_components":len({c0[k] for k in nodes.values() if k is not None}),
            "updated_node_components":len({c1[k] for k in nodes.values() if k is not None}),
            "attached":transfers,"pairs":pairs,"newly_connected_node_pairs":changed},updated


def main():
    """Проверить версию всех сертификатов и записать сводку."""
    windows=[]
    config=read(HERE/"windows.json")
    baseline=read(BASE/"grid-connected.json")
    for win in config:
        d=read(DATA/f"{win['id']}.json")
        if d["scene_sha256"]!=baseline["scene_sha256"] or d["robot"]!=baseline["robot"]:
            raise ValueError(f"Исходные данные отличаются: {win['id']}")
        result,=d["windows"]
        if any(result[key]!=v for key,v in win.items()):
            raise ValueError(f"Параметры зоны изменились: {win['id']}")
        windows.append(result)
    summary,updated=compare(baseline,windows)
    write_json(DATA/"comparison.json",{"windows":windows,"connectivity":summary,
                                   "scene_sha256":baseline["scene_sha256"],"robot":baseline["robot"]})
    write_json(DATA/"grid-refined.json",updated)
    print(summary["baseline"],summary["updated"],summary["newly_connected_node_pairs"],flush=True)


if __name__=="__main__":
    main()
