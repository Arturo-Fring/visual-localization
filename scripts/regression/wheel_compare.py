"""Парные вмешательства. Только сохранённые RGB, признаки, геометрия локальных опор."""

import json
import sys

import cv2
import numpy as np
from sensors import reference
from vision import features, match, solve
from wheel_map import ROOT, Wheel, geometry
from wheel_relay import CACHE, pose, queries


def combinations():
    from functools import lru_cache

    f, q = Wheel(), Wheel(True)
    source = json.loads((ROOT / "answers.json").read_text())["rows"]
    ref = lru_cache(1024)(lambda j: reference(f, j))
    a = np.load(CACHE / "points.npz")
    X, off = a["xyz"], a["off"]
    result = []
    for i, sp, pairs in queries():
        if i % 10:
            continue
        uv, d, _ = features(q, i, "xfeat")
        out = {}

        def register(key, j, x, p, method, out=out):
            arr = out.setdefault(key, [])
            T = solve(x, p, f.K, method=method)
            if T is not None:
                H, ids, err = T
                arr.append({"j": int(j), "T": H.tolist(), "n": len(ids), "error": err})

        for kind, top in [("vlad", source[i]["top"]), ("eigen", pairs["view"][:8])]:
            for j in top:
                x, desc, _ = ref(int(j))
                u, v = match(desc, d).T
                if kind == "eigen":
                    register("eigen", j, x[u], uv[v], cv2.SOLVEPNP_EPNP)
                register(kind + "_ap", j, x[u], uv[v], cv2.SOLVEPNP_AP3P)
                if len(u) and len(d) >= 2:
                    sim = desc[u] @ d.T
                    best = sim[np.arange(len(u)), v]
                    sim[np.arange(len(u)), v] = -2
                    keep = (1 - best) < 0.86**2 * (1 - sim.max(1))
                    register(
                        kind + "_ratio", j, x[u[keep]], uv[v[keep]], cv2.SOLVEPNP_AP3P
                    )
        for k, j in enumerate(pairs["view"][:8]):
            ok = pairs["ratio"][k] < 0.86
            x = X[off[j] + pairs["ref"][k, ok].astype(int)] @ f.rots[j % 6].T
            p = sp[pairs["query"][k, ok]]
            register("sift_ep", j, x, p, cv2.SOLVEPNP_EPNP)
            register("sift_ap", j, x, p, cv2.SOLVEPNP_AP3P)
        result.append(out)
        if i % 500 == 0:
            print("pairs", i, flush=True)
    (CACHE / "combinations.json").write_text(json.dumps(result, allow_nan=False))


def legacy(m, dest):
    """Отдельная глобальная база для каждого связного базиса. Поиск общий по всем видам."""
    from decision import features as evidence
    from decision import rank
    from locator import Locator
    from observations import Room
    from scipy.sparse import csr_matrix
    from scipy.spatial import cKDTree

    f = Wheel()
    P, C = m["P"], m["C"]
    a = np.load(CACHE / "points.npz")
    off = a["off"]
    views = np.repeat(np.arange(len(off) - 1), np.diff(off))
    xyz = (a["xyz"] + P[views // 6]).astype("f")
    w = dict(np.load(".lab/room/weights.npz"))
    matches = {k: dict(np.load(CACHE / (k + ".npz"))) for k in ("room", "anchor")}
    # Разные фрагменты не совмещаем по истине. Идентификаторы треков из 8-см ячеек XYZ.
    cell = np.rint(xyz / 0.08).astype("i8")
    keys = ((C[views // 6] * 4096 + cell[:, 0]) * 4096 + cell[:, 1]) * 4096 + cell[:, 2]
    _, track = np.unique(keys, return_inverse=True)
    inc = csr_matrix(
        (np.ones(len(track), "f"), (views, track)),
        shape=(len(f.files), track.max() + 1),
    )
    inc.data[:] = 1.0
    freq = np.diff(inc.tocsc().indptr).clip(1)
    graph = (inc @ inc.T).tocsr()
    den = np.sqrt(graph.diagonal().clip(1))
    print("bank", len(track), len(freq), flush=True)

    class Neighborhood:
        def __init__(self, kind):
            self.kind = kind

        def __getitem__(self, j):
            dist = np.linalg.norm(P[views_all // 6] - P[j // 6], axis=1)
            if self.kind == "spatial":
                return np.where(C[views_all // 6] == C[j // 6], dist, np.inf)
            s = graph.getrow(j).toarray()[0] / den / den[j]
            return np.where(C[views_all // 6] == C[j // 6], s, -np.inf)

    views_all = np.arange(len(f.files))
    anchors = {}
    for c in sorted(set(C)):
        ids = np.flatnonzero(C == c)
        obj = Locator.__new__(Locator)
        obj.vertices = P[ids] - [0, 0, 0.55]
        obj.label = ids
        obj.view = views
        obj.xyz = xyz
        obj.uv = np.zeros((len(views), 2), "f") if not anchors else anchors[0].uv
        anchors[int(c)] = obj
    out = []
    for i, p, _ in queries():
        if i % 10:
            continue
        answer = {}
        for name, log in matches.items():
            l, r = log["off"][i // 10 : i // 10 + 2]
            ix, ratio = log["ix"][l:r], log["ratio"][l:r]
            assert len(ix) == len(p)
            station = views[ix] // 6
            votes = np.bincount(C[station], weights=np.maximum(0.95 - ratio, 0) ** 2)
            c = int(votes.argmax())
            use = C[station] == c
            cv2.setRNGSeed(443)
            if name == "anchor":
                h = anchors[c].fit(p[use], f.K, ix[use], ratio[use], full_rotation=True)
                answer[name] = []
                if h:
                    j = h["node"]
                    ans = pose(
                        j,
                        np.asarray(h["center"]) - P[j],
                        np.asarray(h["rotation"]),
                        -1,
                        h["n"],
                        h["thickness"],
                    )
                    answer[name].append(ans)
                    answer["volume"] = ans if Locator.supported(h) else None
                continue
            obj = Room.__new__(Room)
            obj.K = f.K
            obj.site = "wheel"
            ids = np.flatnonzero(C == c)
            obj.refs = P[ids, :2]
            obj.tree = cKDTree(obj.refs)
            obj.angles = np.zeros(len(ids))
            obj.cov = Neighborhood("cov")
            obj.distance = Neighborhood("spatial")
            # Локальная нумерация треков не должна менять дедупликацию.
            compact, local = np.unique(track[ix[use]], return_inverse=True)
            selected = ix[use]
            obj.inc = inc[:, compact]
            obj.freq = freq[compact]
            obj.b = {
                "xyz": xyz[selected],
                "cams": P[ids],
                "view": views[selected],
                "track": local,
            }
            hs = obj.propose(p[use], np.arange(len(selected)), ratio[use])
            for h in hs:
                h.update(age=0, local=0, salad=0, hist=0)
            score = rank(hs, evidence(hs, [], 0.72, [0.72]), w, "plain")
            answer[name] = []
            for h, s in zip(hs, score, strict=True):
                j = ids[h["ref"]]
                ans = pose(j, np.array(h["c"]) - P[j], np.array(h["r"]), -1, h["n"], s)
                ans["kind"] = h["kind"]
                answer[name].append(ans)
        out.append(answer)
        if i % 500 == 0:
            print("legacy", i, flush=True)
    dest.write_text(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    if "legacy" in sys.argv:
        legacy(geometry("checked"), CACHE / "legacy.json")
    else:
        combinations()
