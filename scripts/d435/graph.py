"""Совместный граф SE(3), покомпонентное решение без фиктивных мостов."""

import sys

import gtsam as g
from base import csv, groups, np, out, read
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree


def solve(site):
    p = out / site
    keys = read(p / "keys.json")
    e = dict(np.load(p / "accepted.npz"))
    rows = list(csv.DictReader((p / "edges.csv").open()))
    pairs, T = e["pairs"], e["T"]
    kinds = np.array([rows[i]["kind"] for i in e["k"]])
    w = np.sqrt(np.clip(np.diff(e["off"]) / 30, 0.25, 4))
    if "--initial" not in sys.argv and (p / "bridges.json").exists():
        for a in read(p / "bridges.json"):
            if a["ok"]:
                pairs = np.vstack([pairs, [a["i"], a["j"]]])
                T = np.concatenate([T, [a["T"]]])
                kinds = np.append(kinds, "flow")
                w = np.append(w, 0.55)

    target = p / ("first.npz" if "--initial" in sys.argv else "graph.npz")
    optimize(site, keys, pairs, T, kinds, w, target)


def optimize(site, keys, pairs, T, kinds, w, target):
    """Единый решатель пилота и контрольных вариантов."""
    N = len(keys)

    def components(mask):
        cost = np.zeros((N, N))
        cost.fill(np.inf)
        np.minimum.at(cost, tuple(pairs[mask].T), 1 / w[mask])
        cost[~np.isfinite(cost)] = 0
        _, lab = connected_components(cost, directed=False)
        ids = np.argsort(-np.bincount(lab))
        return cost, np.argsort(ids)[lab]

    mask = np.ones(len(T), bool)
    scale = 0.008 if site.startswith(("head", "body")) else 0.022

    def build(mask):
        cost, L = components(mask)
        tree = minimum_spanning_tree(cost).toarray()
        adj = [[] for i in keys]
        for a, ((i, j), t) in enumerate(zip(pairs, T)):
            if mask[a] and tree[i, j] and tree[i, j] == 1 / w[a]:
                adj[i].append((j, t))
                adj[j].append((i, np.linalg.inv(t)))
        G = g.NonlinearFactorGraph()
        x = g.Values()
        diag = g.noiseModel.Diagonal.Sigmas
        for root in range(N):
            if x.exists(root):
                continue
            x.insert(root, g.Pose3())
            G.add(g.PriorFactorPose3(root, g.Pose3(), diag(np.ones(6) * 1e-5)))
            stack = [root]
            while stack:
                i = stack.pop()
                for j, t in adj[i]:
                    if not x.exists(int(j)):
                        x.insert(int(j), x.atPose3(int(i)).compose(g.Pose3(t)))
                        stack.append(int(j))
        for k in np.flatnonzero(mask):
            i, j = pairs[k]
            noise = diag(np.array([0.012] * 3 + [scale] * 3) / w[k])
            rob = g.noiseModel.Robust.Create(
                g.noiseModel.mEstimator.Huber.Create(2.5), noise
            )
            G.add(g.BetweenFactorPose3(int(i), int(j), g.Pose3(T[k]), rob))
        y = g.LevenbergMarquardtOptimizer(G, x).optimize()

        def arr(v):
            return np.array([v.atPose3(i).matrix() for i in range(N)])

        return L, arr(x), arr(y), G.error(x), G.error(y)

    def residual(x):
        d = np.linalg.inv(x[pairs[:, 0]] @ T) @ x[pairs[:, 1]]
        return np.linalg.norm(d[:, :3, 3], axis=1), np.rad2deg(
            np.arccos(
                np.clip((np.trace(d[:, :3, :3], axis1=1, axis2=2) - 1) / 2, -1, 1)
            )
        )

    L, init, X, _, _ = build(mask)
    m, r = residual(X)
    mask = (m < scale * 5) & (r < 5)
    L, init, X, before, after = build(mask)
    m, r = residual(X)
    m0, r0 = residual(init)
    np.savez(
        target,
        pairs=pairs,
        T=T,
        kinds=kinds,
        L=L,
        init=init,
        X=X,
        mask=mask,
        m=m,
        r=r,
        m0=m0,
        r0=r0,
    )
    good = mask & (L[pairs[:, 0]] == 0)
    print(
        site,
        np.bincount(L),
        {k: int(sum(good & (kinds == k))) for k in np.unique(kinds)},
        "pruned",
        sum(~mask),
        "cost",
        before,
        after,
    )
    for k in ["near", "far", "cross", "flow"]:
        a = good & (kinds == k)
        if a.any():
            print(
                k,
                np.percentile(m0[a], [50, 90]),
                np.percentile(m[a], [50, 90]),
                np.percentile(r[a], [50, 90]),
            )
    print("spans", np.ptp(X[L == 0, :3, 3], axis=0))
    for n in groups[site.removesuffix("_masked")]:
        idx = [i for i, (s, _) in enumerate(keys) if s == n]
        import itertools

        print(
            n,
            [
                (k, keys[block[0]][1], keys[block[-1]][1])
                for k, sub in itertools.groupby(idx, key=L.__getitem__)
                if (block := list(sub))
            ],
        )


if __name__ == "__main__":
    for site in sys.argv[1:]:
        if site != "--initial":
            solve(site)
