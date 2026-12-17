"""Дополнительные контроли. Видимость измеренных поверхностей и поиск на общем банке."""

import json
import sys
import time
from functools import lru_cache

import cv2
import numpy as np
from decisions import compact, eligible, neighborhood
from infer import Policy
from localize import dictionary, verify, vlad
from sensors import B, Sensor, bank, folder
from vision import features, lift, move


def patch_cost(points, gray, K, T):
    # Один передний отсчёт на ячейку, пустые лучи вообще не штрафуются.
    world = np.vstack(points)
    q = move(world[:, :3], np.linalg.inv(T)) @ K.T
    i, j = np.rint(q[:, :2] / q[:, 2:].clip(0.01)).astype(int).T
    valid = (q[:, 2] > 0.25) & (i >= 0) & (j >= 0) & (i < 480) & (j < 360)
    idx = np.flatnonzero(valid)
    idx = idx[np.argsort(q[idx, 2])]
    cell = (j[idx] // 6) * 80 + i[idx] // 6
    idx = idx[np.unique(cell, return_index=True)[1]]
    if len(idx) < 120:
        return 0.0, len(idx)
    delta = world[idx, 3] - gray[j[idx], i[idx]]
    delta -= np.median(delta)
    # Отсечённая логарифмическая потеря, одинаковый вес каждой области экрана.
    v = (i[idx] // 120) + 4 * (j[idx] // 120)
    count = np.bincount(v, minlength=12)
    cost = np.bincount(v, np.minimum(np.log1p((delta / 12) ** 2), 3), minlength=12)
    ok = count >= 10
    return float((cost[ok] / count[ok]).mean()) if ok.any() else 0.0, len(idx)


def patch(test):
    site = "office" if test == "office2" else test
    f = Sensor(site)
    q = Sensor(test, True)
    base = json.loads((B / (test + "-decisions.json")).read_text())
    g = Policy(B / site)
    y, x = np.mgrid[3:360:7, 3:480:7]
    uv = np.c_[x.ravel(), y.ravel()]

    def gray(rgb):
        return cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY), (9, 9), 2)

    @lru_cache(40)
    def cloud(j):
        i = base["ids"][j]
        xyz = lift(uv, f.depth(i), f.K)
        return np.c_[xyz, gray(f.rgb(i))[y, x].ravel()][
            (xyz[:, 2] > 0.25) & (xyz[:, 2] < 8)
        ]

    for row in base["rows"]:
        tick = time.perf_counter()
        candidates = sorted(
            [h for h in row["h"] if eligible(h)], key=lambda h: -h["score"]
        )[:3]
        if candidates:
            img = gray(q.rgb(row["i"]))
            for h in candidates:
                j = h["j"]
                points = [cloud(j)]
                for mode in ("single", "multi"):
                    if mode == "multi":
                        for k in neighborhood(g, j)[:2]:
                            p = cloud(k)
                            points.append(
                                np.c_[move(p[:, :3], g.transform[j, k]), p[:, 3]]
                            )
                    cost, n = patch_cost(points, img, q.K, h["T"])
                    h[mode] = [cost, n]
        for mode in ("single", "multi"):
            best = min(
                candidates,
                key=lambda h: h[mode][0] - 0.25 * np.log(h["score"]),
                default=None,
            )
            row["choices"][mode] = compact(best)
        row["surface_s"] = time.perf_counter() - tick
    dest = B / (test + "-decisions.json")
    dest.write_text(json.dumps(base))
    print(test, "surfaces", flush=True)


def global_index(site):
    f = Sensor(site)
    q = Sensor(site, True)
    m = np.load(folder(site) / "map.npz")
    # В кэше Transfer SALAD вычислен через один кадр. Сравнение на пересечении ID.
    left = np.load(f.base / "appearance.npz")
    right = dict(np.load(q.base / "appearance.npz"))
    ids, i, _ = np.intersect1d(left["ids"], m["ids"], return_indices=True)
    refs = bank(f, ids)
    code = dictionary(refs)
    for name in ("salad", "common"):
        start = time.perf_counter()
        index = (
            left["vec"][i].astype("f")
            if name == "salad"
            else np.stack([vlad(a[3], code) for a in refs])
        )
        setup = time.perf_counter() - start
        rows = []
        for t, k in enumerate(q.queries()):
            p, d, _ = features(q, k, "xfeat")
            tic = time.perf_counter()
            vec = (
                right["vec"][right["ids"] == k][0].astype("f")
                if name == "salad"
                else vlad(d, code)
            )
            score = index @ vec
            top = np.argsort(-score)[:8]
            retrieve = time.perf_counter() - tic
            hs = [
                h
                for r, j in enumerate(top)
                if (h := verify(refs[j], p, d, q.K, r, score[j]))
            ]
            rows.append(
                {
                    "i": k,
                    "h": hs,
                    "attempts": top.tolist(),
                    "search": time.perf_counter() - tic,
                    "retrieval": retrieve,
                }
            )
        size = (
            index.nbytes
            + sum(a[3].nbytes + a[4].nbytes for a in refs)
            + (0 if name == "salad" else code.nbytes)
        )
        data = {
            "rows": rows,
            "setup": setup,
            "ids": ids.tolist(),
            "mb": size / 1e6,
            "covered": None,
            "seen": len(f.survey()),
            "reasons": None,
        }
        (B / (site + "-search-" + name + ".json")).write_text(json.dumps(data))
        print(site, name, len(ids), flush=True)


if __name__ == "__main__":
    for s in sys.argv[2:]:
        (patch if sys.argv[1] == "patch" else global_index)(s)
