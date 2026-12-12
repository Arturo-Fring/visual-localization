"""Демонстрационные узлы и физические пути из проверенной решётки."""
from collections import defaultdict
import heapq

import numpy as np


def certified_graph(audit, spec):
    """Назначить точки к узлам по расстоянию вдоль проверенных переходов."""
    pos = {k:np.asarray(p) for k,p in audit["vertices"].items()}
    adj = defaultdict(list)
    paths = {}
    for row in audit["edges"]:
        a,b = row["ends"]
        p = np.asarray(row["xyz"])
        w = float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum())
        adj[a].append((b,w))
        adj[b].append((a,w))
        paths[a,b],paths[b,a] = p,p[::-1]
    components = []
    remaining = set(adj)
    while remaining:
        start = min(remaining)
        remaining.remove(start)
        q = [start]
        for a in q:
            for b,_ in adj[a]:
                if b in remaining:
                    remaining.remove(b)
                    q.append(b)
        components.append(sorted(q))
    components.sort(key=lambda c:(-len(c),c[0]))
    component_by_vertex = {v:i for i,c in enumerate(components) for v in c}
    nodes, used, skipped = {}, set(), []
    candidate_keys = [k for c in components if len(c)>=spec["minimum_component_vertices"] for k in c]
    coords = np.array([pos[k] for k in candidate_keys])
    for entry in spec["anchors"]:
        dist = np.linalg.norm(coords-np.asarray(entry["xyz_m"]),axis=1)
        available = [candidate_keys[i] for i in np.argsort(dist) if dist[i]<=spec["anchor_radius_m"]
                     and candidate_keys[i] not in used
                     and all(np.linalg.norm(coords[i]-pos[k])>=spec["minimum_node_spacing_m"] for k in used)]
        if not available:
            skipped.append(entry["id"])
            continue
        key = available[0]
        used.add(key)
        nodes[entry["id"]] = {**entry,"xyz_m":pos[key].tolist(),"vertex":key,
                              "component":component_by_vertex[key]}
        if len(nodes)==spec["node_budget"]:
            break
    if not nodes:
        raise ValueError("Нет сертифицированных точек около заданных ориентиров")
    distance, owner, parent = {},{},{}
    heap = []
    for ident,row in nodes.items():
        key = row["vertex"]
        heapq.heappush(heap,(0.,ident,key,None))
    while heap:
        value,ident,key,prev = heapq.heappop(heap)
        if key in distance:
            continue
        distance[key],owner[key],parent[key] = value,ident,prev
        for other,w in adj[key]:
            if other not in distance:
                heapq.heappush(heap,(value+w,ident,other,key))
    connections = {}
    for a,b in paths:
        if a not in owner or b not in owner or owner[a]>=owner[b]:
            continue
        key = owner[a],owner[b]
        w = distance[a]+distance[b]+np.linalg.norm(pos[a]-pos[b])
        if key not in connections or w<connections[key][0]:
            connections[key] = (w,a,b)

    def back(key):
        chain = [key]
        while parent[key] is not None:
            key = parent[key]
            chain.append(key)
        return chain

    edges = []
    for ends, (_,a,b) in sorted(connections.items()):
        chain = back(a)[::-1]+back(b)
        pieces = [paths[x,y] for x,y in zip(chain,chain[1:])]
        for first,second in zip(pieces,pieces[1:]):
            if np.linalg.norm(first[-1]-second[0])>.025:
                raise ValueError("Проверенные отрезки не стыкуются")
        polyline = np.concatenate([pieces[0],*(p[1:] for p in pieces[1:])])
        edges.append({"ends":ends,"xyz_m":polyline.tolist(),"grid_path":chain,
                      "length_m":float(np.linalg.norm(np.diff(polyline,axis=0),axis=1).sum())})
    groups = len({v["component"] for v in nodes.values()})
    return nodes,edges,{"skipped_anchors":skipped,"components_total":len(components),
                        "component_sizes":[len(c) for c in components],"display_components":groups,
                        "independent_cycles":len(edges)-len(nodes)+groups}
