"""Контрольный BA с опорой на метрические позы и общими RGB-треками."""

import gtsam as g
from base import R, np, out
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def run(site):
    p = out / site
    f = dict(np.load(p / "graph.npz"))
    e = dict(np.load(p / "accepted.npz"))
    a = dict(np.load(p / "matches.npz"))
    x = f["X"]
    idx = np.flatnonzero(f["L"] == 0)
    keep = (f["mask"] & (f["L"][f["pairs"][:, 0]] == 0))[: len(e["k"])]
    i, j = e["ij"][np.repeat(keep, np.diff(e["off"]))].T
    _, l = connected_components(
        coo_matrix((np.ones(len(i)), (i, j)), shape=(len(a["uv"]),) * 2), directed=False
    )
    order = np.argsort(l)
    off = np.r_[0, np.cumsum(np.bincount(l))]
    tracks = np.flatnonzero((np.diff(off) >= 4) & (np.diff(off) <= 30))
    G = g.NonlinearFactorGraph()
    v = g.Values()
    diag = g.noiseModel.Diagonal.Sigmas
    K = g.Cal3_S2(R[0, 0], R[1, 1], 0, R[0, 2], R[1, 2])
    for k in idx.tolist():
        v.insert(k, g.Pose3(x[k]))
        G.add(
            g.PriorFactorPose3(
                k, g.Pose3(x[k]), diag(np.array([0.008] * 3 + [0.015] * 3))
            )
        )
    rob = g.noiseModel.Robust.Create(
        g.noiseModel.mEstimator.Huber.Create(2.0), g.noiseModel.Isotropic.Sigma(2, 1.8)
    )
    n = 0
    obs = 0
    for id in np.random.default_rng(42).permutation(tracks):
        track = order[off[id] : off[id + 1]]
        cams = np.searchsorted(a["off"][1:], track, side="right")
        if len(set(cams)) != len(track):
            continue
        points = (x[cams, :3, :3] @ a["xyz"][track, :, None])[:, :, 0] + x[cams, :3, 3]
        pt = np.median(points, axis=0)
        if np.linalg.norm(points - pt, axis=1).max() > 0.09:
            continue
        key = 10000 + n
        v.insert(key, pt)
        for cam, z in zip(cams, a["uv"][track]):
            G.add(
                g.GenericProjectionFactorCal3_S2(z.astype(float), rob, int(cam), key, K)
            )
            obs += 1
        n += 1
        if n >= 3500:
            break
    params = g.LevenbergMarquardtParams()
    params.setMaxIterations(12)
    y = g.LevenbergMarquardtOptimizer(G, v, params).optimize()
    adjusted = x.copy()
    for k in idx.tolist():
        adjusted[k] = y.atPose3(k).matrix()
    print(
        site,
        n,
        obs,
        G.error(v),
        G.error(y),
        np.percentile(
            np.linalg.norm((adjusted - x)[idx, :3, 3], axis=1), [50, 90, 100]
        ),
    )
    np.save(p / "ba.npy", adjusted)


for site in ["lab1", "lab2"]:
    run(site)
