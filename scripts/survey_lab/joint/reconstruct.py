"""Сохраняет ID Survey Lab и достраивает связи через измеренные промежуточные кадры."""

import json
import sys
import time
from functools import lru_cache

import networkx as nx
import numpy as np
from bundle import observations, optimize
from rigid import check, covariance, image, refine
from sensors import B, Sensor, bank, folder
from vision import angle, match, move


def assemble(site):
    start = time.perf_counter()
    f = Sensor(site)
    old = folder(site)
    ids = np.load(old / "map.npz")["ids"]
    refs = bank(f, ids)
    graph = nx.Graph()
    graph.add_nodes_from(range(len(ids)))
    dense = json.loads((B / (site + "-slide.json")).read_text())
    sequence = {i: j for j, i in enumerate(f.survey())}

    def add(i, j, T, kind, count=1):
        a, b = refs[i], refs[j]
        u, v = match(a[3], b[3]).T
        x = a[4][u]
        y = b[4][v]
        r = np.linalg.norm(move(y, T) - x, axis=1)
        good = r < 0.09
        n = int(good.sum())
        med = float(np.median(r[good])) if n else 0.09
        if n >= 6:
            C = covariance(x[good], med)
        else:
            C = np.diag([0.09**2] * 3 + [0.025**2] * 3)
        if kind == "chain":
            C *= count
        graph.add_edge(
            i,
            j,
            T=T,
            cov=C,
            kind=kind,
            loop=kind == "loop",
            residual=med,
            inliers=n,
            matches=np.c_[u[good], v[good]].tolist(),
        )

    for i in range(len(ids) - 1):
        steps = dense[sequence[ids[i]] : sequence[ids[i + 1]]]
        if all(r["ok"] for r in steps):
            T = np.eye(4)
            for r in steps:
                T = T @ r["T"]
            add(i, i + 1, T, "chain", len(steps))
    chain = graph.copy()
    chain_pose, component, _ = tree(chain)
    review = []

    @lru_cache(12)
    def frame(i):
        return image(f, ids[i])

    for h in json.loads((old / "links.json").read_text()):
        i, j = h["i"], h["j"]
        if graph.has_edge(i, j):
            continue
        T = np.asarray(h["T"])
        a, b = frame(i), frame(j)
        d = check(T, a, b, f.K)
        loop = h["loop"]
        reason = "accepted"
        if loop and (d["rays"] < 200 or d["conflict"] > 0.05):
            reason = "depth"
        if not loop and d["rays"] >= 200 and d["conflict"] > 0.12:
            reason = "depth"
        cycle = None
        if component[i] == component[j]:
            E = np.linalg.inv(chain_pose[j]) @ chain_pose[i] @ T
            cycle = [float(np.linalg.norm(E[:3, 3])), float(angle(E))]
            if reason == "accepted" and (cycle[0] > 0.25 or cycle[1] > 10):
                reason = "cycle"
        review.append(dict(i=i, j=j, loop=loop, reason=reason, cycle=cycle, **d))
        if reason != "accepted":
            continue
        if d["rays"] > 500 and d["hit"] > 0.65:
            new = refine(T, a, b, f.K)
            if new is not None:
                delta = np.linalg.inv(T) @ new
                if np.linalg.norm(delta[:3, 3]) < 0.10 and angle(delta) < 4:
                    T = new
        add(i, j, T, "loop" if loop else "sparse")
    raw, c, anchors = tree(graph)
    out = B / site
    out.mkdir(exist_ok=True)
    links = [dict(i=i, j=j, **h) for i, j, h in graph.edges(data=True)]
    (out / "links.json").write_text(json.dumps(links, default=lambda v: v.tolist()))
    (out / "review.json").write_text(json.dumps(review))
    times = {"edges": time.perf_counter() - start}

    def timed(key, fn, *args):
        t = time.perf_counter()
        res = fn(*args)
        times[key] = time.perf_counter() - t
        return res

    plain, _ = timed("plain", optimize, graph, raw, f.K, anchors, None, None, False)
    pgo, _ = timed("pgo", optimize, graph, raw, f.K, anchors)
    obs, points, shared = timed("tracks", observations, graph, refs, pgo)
    ba, X = timed("ba", optimize, graph, pgo, f.K, anchors, obs, points)
    np.savez(
        out / "map.npz",
        ids=ids,
        component=c,
        raw=raw,
        poses=pgo,
        plain=plain,
        ba=ba,
        xyz=X,
        obs=obs,
        K=f.K,
        chain=chain_pose,
        chain_component=component,
    )
    info = {
        "seconds": times,
        "shared": shared,
        "points": len(points),
        "obs": len(obs),
        "features": sum(len(a[4]) for a in refs),
    }
    (out / "stats.json").write_text(json.dumps(info))
    print(site, len(anchors), len(links), info, flush=True)


def tree(graph):
    P = np.tile(np.eye(4), (len(graph), 1, 1))
    c = np.zeros(len(graph), int)
    anchors = []
    for i, j, h in graph.edges(data=True):
        h["order"] = {"chain": 0, "sparse": 1, "loop": 2}[h["kind"]]
    mst = nx.minimum_spanning_tree(graph, weight="order")
    for num, group in enumerate(
        sorted(nx.connected_components(mst), key=len, reverse=True)
    ):
        c[list(group)] = num
        anchors.append(min(group))
        for i, j in nx.bfs_edges(mst, min(group)):
            T = mst[i][j]["T"]
            P[j] = P[i] @ (T if i < j else np.linalg.inv(T))
    return P, c, anchors


if __name__ == "__main__":
    for s in sys.argv[1:]:
        assemble(s)
