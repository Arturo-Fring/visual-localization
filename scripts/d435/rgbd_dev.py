"""Два режима выдачи на development. Карта фиксирована, опора оценки исключена из ICP."""

import sys
from copy import deepcopy

from base import csv, np, out, read, save
from dense import grid, icp
from rescue import differences
from windows import root, sites


def run(wide):
    rows = read(root / "rp_all_full.json")
    rgb = deepcopy(rows)
    for r in rgb:
        a = r["answer"]
        h = r.get("leader")
        if not (
            a
            and h
            and h[8] >= 10
            and h[14] >= 0.03
            and h[20] > 0.5
            and a["support"] >= 2
        ):
            r["answer"] = None
    if not wide:
        save(root / "rgb.json", rgb)
    models = {}
    for s in sites:
        g = dict(np.load(root / s / "aug.npz"))
        P = np.load(root / s / "basis.npy") @ g["X"]
        keys = read(out / s / "keys.json")
        assert all("query" not in n for n, i in keys)
        models[s] = (P, keys, g["L"])
    for n in ("query_01", "stereo_query"):
        stamps = list(csv.DictReader((out / n / "frames.csv").open()))
        for r in rows:
            if r["seq"] != n or not r["answer"]:
                continue
            i = r["i"]
            a = r["answer"]
            s = a["map"]
            j = r["ref"]
            r["answer"] = None
            stamp = stamps[i]
            if abs(float(stamp["rgb_original_ms"]) - float(stamp["depth_ms"])) > 10:
                continue
            P, keys, L = models[s]
            A = np.eye(4)
            A[:3, 3] = a["xyz"]
            A[:3, :3] = np.array(r["rotation"]).T
            cost = np.linalg.norm(P[:, :3, 3] - A[:3, 3], axis=1) + 1.5 * (
                1 - P[:, :3, 2] @ A[:3, 2]
            )
            # Запрещены выбранная опора и ещё по два соседних ключевых кадра.
            cand = [
                k
                for k in cost.argsort()
                if not L[k] and abs(k - j) > 2 and cost[k] < 1.8
            ][: (9 if wide else 3)]
            hyp = []
            for k in cand:
                t, q, ok = icp(grid(*keys[k]), grid(n, i), np.linalg.inv(P[k]) @ A)
                if ok and q > (0.16 if wide else 0.23):
                    hyp.append((q, int(k), P[k] @ t))
            r["icp"] = [(q, k) for q, k, t in hyp]
            if len(hyp) < 2:
                continue
            if wide:

                def strength(item, hyp=hyp):
                    return sum(
                        z
                        for z, l, T in hyp
                        if abs(l - item[1]) >= 2
                        for d, w in [differences(item[2], T)]
                        if d < 0.055 and w < 0.04
                    )

                q, k, B = max(hyp, key=lambda a: strength(a) + a[0])
                if not strength((q, k, B)):
                    continue
            else:
                q, k, B = max(hyp, key=lambda h: h[0])
            if not any(
                d < 0.055 and w < 0.04
                for z, l, T in hyp
                if l != k
                for d, w in [differences(B, T)]
            ):
                continue
            r["answer"] = a
            r["rotation"] = B[:3, :3].T
            a["xyz"] = B[:3, 3]
            a["yaw"] = np.arctan2(B[1, 2], B[0, 2])
    save(root / ("multi.json" if wide else "rgbd.json"), rows)


if __name__ == "__main__":
    run("wide" in sys.argv)
