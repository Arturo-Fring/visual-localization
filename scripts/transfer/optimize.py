"""Оптимизация графа поз GTSAM. Инициализация деревом наиболее точных измерений."""

import heapq
import sys

import gtsam as gt
import numpy as np
from workspace import ROOT


def solve(site):
    path = ROOT / "atlas" / site / "metric"
    z = np.load(path / "backproject.npz")
    n = len(z["pitch"])
    raw = np.load(path / "measured.npz")["edges"]
    i, j = raw[:, :2].T.astype(int)
    support, err, radius = raw[:, 5:].T
    # Внутри непрерывного участка оцениваем динамический масштаб из согласованных пар.
    delta = np.linalg.norm(raw[:, 2:4], axis=1)
    typical = np.median(delta[j - i == 1])
    local = (i < n // 2) == (j < n // 2)
    good = (~local | (delta < 2 * typical * (j - i))) & (radius > 0)
    sigma = np.maximum(err, 0.01) / np.sqrt(support)
    adj = [[] for _ in range(n)]
    pose = []
    for k, row in enumerate(raw):
        pose.append(gt.Pose2(*row[2:5]))
        if not good[k]:
            continue
        quality = sigma[k] * np.hypot(1, 1 / radius[k])
        a, b = i[k], j[k]
        adj[a].append((quality, k, int(b)))
        adj[b].append((quality, k, int(a)))
    remaining = set(range(n))
    components = []
    while remaining:
        group = {}
        queue = [(0, -1, min(remaining))]
        while queue:
            _, k, u = heapq.heappop(queue)
            if u not in remaining:
                continue
            remaining.remove(u)
            if k < 0:
                group[u] = gt.Pose2()
            elif i[k] == u:
                group[u] = group[j[k]].compose(pose[k].inverse())
            else:
                group[u] = group[i[k]].compose(pose[k])
            for entry in adj[u]:
                if entry[2] in remaining:
                    heapq.heappush(queue, entry)
        components.append(group)
    group = max(components, key=len)
    used = good & np.isin(i, list(group))
    values = gt.Values()
    for u, x in group.items():
        values.insert(u, x)

    def array(v):
        centers = np.full((n, 3), np.nan)
        for u in group:
            p = v.atPose2(u)
            centers[u] = [p.x(), p.y(), p.theta()]
        return centers

    record = {"tree": array(values)}
    # Переход от грубой устойчивой оценки к точной при том же наборе факторов.
    for scale, loss in [(10, "Huber"), (1, "Huber"), (1, "Cauchy")]:
        graph = gt.NonlinearFactorGraph()
        graph.add(
            gt.PriorFactorPose2(
                min(group), gt.Pose2(), gt.noiseModel.Isotropic.Sigma(3, 1e-5)
            )
        )
        kernel = getattr(gt.noiseModel.mEstimator, loss).Create(2.795)
        for k in np.flatnonzero(used):
            sig = sigma[k] * scale
            noise = gt.noiseModel.Diagonal.Sigmas(np.array([sig, sig, sig / radius[k]]))
            factor = gt.noiseModel.Robust.Create(kernel, noise)
            graph.add(gt.BetweenFactorPose2(int(i[k]), int(j[k]), pose[k], factor))
        start = graph.error(values)
        values = gt.LevenbergMarquardtOptimizer(graph, values).optimize()
        print(
            site,
            len(group),
            used.sum(),
            loss,
            scale,
            round(start),
            round(graph.error(values)),
            flush=True,
        )
        record[loss + str(scale)] = array(values)
    np.savez(path / "poses.npz", **record)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        solve(s)
