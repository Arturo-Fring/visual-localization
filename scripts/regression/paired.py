"""Одинаковые попытки поиска, разные банки. Без доступа к эталонной траектории."""

import json
import sys
import time
from functools import lru_cache

import cv2
import numpy as np
from acquire import D, O, Q
from decisions import choose, neighborhood
from infer import Policy
from localize import dictionary, fit_pairs, vlad
from sensors import B, Sensor
from vision import features, lift, match


def sensors():
    f = Sensor("office")
    extra = Sensor("office")
    extra.site = "audit_views"
    extra.files = sorted((O / "rgb").glob("*.png"))
    q = Sensor("office", True)
    q.site = "audit_rgb"
    q.stream = "query"  # Все 450 файлов уже выбраны через один и тот же интервал.
    q.base = Q
    q.files = sorted((Q / "rgb").glob("*.png"))
    assert (len(f.files), len(extra.files), len(q.files)) == (3034, 822, 450)
    return f, extra, q


def banks():
    g = np.load(O / "groups.npz")
    joint = np.load(B / "office/map.npz")["ids"]

    def fixed(n):
        return np.linspace(0, n - 1, len(joint)).round().astype(int)

    return {
        "joint": joint,
        "thin": fixed(1517),
        "balanced": fixed(3034),
        "first": np.arange(1517),
        "both": np.arange(3034),
        "pano": g["pano"],
        "uniform": np.r_[joint, g["uniform"]],
        "target": np.r_[joint, g["target"]],
        "prefix": np.r_[joint, np.arange(1517, int(g["prefix"]))],
        "common": joint[joint % 2 == 0],
    }


def ref(f, extra, i, kind="xfeat"):
    if i < 3034:
        z = f.depth(i)
        if kind == "sift":
            a = np.load(D / "keys" / f"{i:05}.npz")
            p, d = a["p"], a["d"]
        else:
            p, d, _ = features(f, i, kind)
    else:
        z = np.load(O / f"{i - 3034:05}.npy").astype("f") * 0.001
        p, d, _ = features(extra, i - 3034, kind)
    x = lift(p, z, f.K)
    ok = (x[:, 2] > 0.25) & (x[:, 2] < 10)
    return (int(i), False, p[ok], d[ok], x[ok])


def match_root(d, e):
    if min(len(d), len(e)) < 7:
        return np.empty((0, 2), int)
    sim = d @ e.T
    i = sim.argmax(1)
    best = sim[np.arange(len(i)), i]
    mutual = sim.argmax(0)[i] == np.arange(len(i))
    sim[np.arange(len(i)), i] = -2
    keep = np.where(mutual & (1 - best < 0.64 * (1 - sim.max(1))))[0]
    return np.c_[keep, i[keep]]


def attempt(r, p, d, K, kind):
    t = time.perf_counter()
    a, b = (match if kind == "xfeat" else match_root)(r[3], d).T
    h = fit_pairs(r, p, a, b, K, 0, 0.0)
    if h:
        h.pop("matches")
    return {"id": r[0], "n": len(a), "h": h, "ms": 1000 * (time.perf_counter() - t)}


def winner(entries):
    return choose([e["h"] for e in entries if e["h"]])


def prepare():
    f, extra, q = sensors()
    for frames in (f, extra, q):
        for i in range(len(frames.files)):
            features(frames, i, "xfeat")
    for i in range(len(q.files)):
        features(q, i, "sift")


def run():
    f, extra, q = sensors()
    group = banks()
    graph = Policy(B / "office")
    node = {i: j for j, i in enumerate(group["joint"])}
    start = time.perf_counter()
    refs = [ref(f, extra, i) for i in range(3856)]

    @lru_cache(852)
    def sift(i):
        return ref(f, extra, i, "sift")

    tic = time.perf_counter()
    words = dictionary([refs[i] for i in group["joint"]])
    index = np.stack([vlad(r[3], words) for r in refs])
    sal = np.load(D / "appearance.npz")
    np.testing.assert_array_equal(sal["ids"], np.arange(0, 3034, 2))
    other = sal["vec"][group["common"] // 2].astype("f")
    gpu = np.load(O / "salad.npz")["vec"]
    info = {
        "load": tic - start,
        "index": time.perf_counter() - tic,
        "bytes": {
            name: sum(sum(a.nbytes for a in refs[i][2:]) + index[i].nbytes for i in ids)
            for name, ids in group.items()
        },
    }
    rows = []
    for k in range(450):
        p, d, tx = features(q, k, "xfeat")
        ps, ds, ts = features(q, k, "sift")
        score = index @ vlad(d, words)
        x = {}

        def get(ids, cache=x, p=p, d=d):
            for i in ids:
                if i not in cache:
                    cache[i] = attempt(refs[i], p, d, q.K, "xfeat")
            return [cache[i] for i in ids]

        trials = {
            name: get(ids[np.argsort(-score[ids])[:8]]) for name, ids in group.items()
        }
        trials["salad"] = get(group["common"][np.argsort(-(other @ gpu[k]))[:8]])
        ids = [a["id"] for a in trials["joint"]]
        lead = max(
            [e["h"] for e in trials["joint"][:3] if e["h"]],
            key=lambda h: h["score"],
            default=None,
        )
        near = (
            [int(group["joint"][j]) for j in neighborhood(graph, node[lead["j"]])]
            if lead
            else []
        )
        trials["graph"] = get(list(dict.fromkeys(ids[:3] + near + ids[3:]))[:8])
        trials["root"] = [attempt(sift(i), ps, ds, q.K, "sift") for i in ids]
        rows.append({"i": k, "x": tx, "root": ts, "trials": trials})
        if k % 50 == 0:
            print(k, round(time.perf_counter() - start, 2), flush=True)
    info["root_bytes"] = sum(sum(a.nbytes for a in sift(i)[2:]) for i in group["joint"])
    (O / "trials.json").write_text(json.dumps({"info": info, "rows": rows}))


if __name__ == "__main__":
    cv2.setRNGSeed(42)
    if "cache" in sys.argv:
        prepare()
    if "run" in sys.argv:
        run()
