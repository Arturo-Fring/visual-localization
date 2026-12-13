"""Согласование замыканий с порядком и локальной формой траектории обследования."""

import sys

import gtsam as gt
import numpy as np
from room_data import ROOT, link


def wrap(a):
    return np.angle(np.exp(1j * a))


def run(mode, site, variant):
    src = ROOT / mode / "atlas" / site
    folder = src / "metric"
    dest = ROOT / (mode + "_" + variant) / "atlas" / site
    out = dest / "metric"
    out.mkdir(exist_ok=True, parents=True)
    for k in ("depth", "rgb", "K.npy", "keys", "loops", "appearance.npz"):
        link(dest / k, src / k)
    for f in ("measured.npz", "backproject.npz", "verify.npz", "seed.npz"):
        link(out / f, folder / f)
    raw = np.load(folder / "measured.npz")["edges"]
    hits, total = np.load(folder / "verify.npz")["stats"].T
    seed = np.load(folder / "seed.npz")
    initial = seed["poses"]
    step = float(seed["speed"])
    n = len(initial)
    u, v = raw[:, :2].T.astype(int)
    z = raw[:, 2] + 1j * raw[:, 3]
    yaw = raw[:, 4]
    # Шкалу метрической ошибки измеряем по разбросу длины короткого шага между соседними кадрами.
    direct = (v == u + 1) & (v != n // 2)
    sd = max(0.005, 1.4826 * np.median(abs(abs(z[direct]) - step)))
    short = (v - u <= 16) & ((v < n // 2) == (u < n // 2))
    plausible = (hits * 2 > total) & (total > 0)
    sigma = np.maximum(0.01, raw[:, 6]) / np.sqrt(raw[:, 5])
    lever = raw[:, 7].clip(0.1)
    values = gt.Values()
    for i, p in enumerate(initial):
        values.insert(i, gt.Pose2(*p))
    base = gt.Values(values)
    result = {"initial": initial}
    xy = initial[:, 0] + 1j * initial[:, 1]
    a = initial[:, 2]
    print(site, step, sd, flush=True)
    for level in [32, 16, 8, 4, 2, 1]:
        graph = gt.NonlinearFactorGraph()
        graph.add(
            gt.PriorFactorPose2(
                0, base.atPose2(0), gt.noiseModel.Isotropic.Sigma(3, 1e-5)
            )
        )
        # Слабая опора на начальное измерение при разрыве визуальной цепочки.
        prior = gt.noiseModel.Diagonal.Sigmas(np.array([step / 3, step / 3, 0.075]))
        for i in range(n - 1):
            if i == n // 2 - 1:
                continue
            graph.add(
                gt.BetweenFactorPose2(
                    i, i + 1, base.atPose2(i).between(base.atPose2(i + 1)), prior
                )
            )
        err = abs((xy[v] - xy[u]) * np.exp(-1j * a[u]) - z)
        angle = abs(wrap(a[v] - a[u] - yaw))
        local = short & (abs(z) < (v - u) * step * 1.5) & (angle < np.pi / 8)
        valid = (local & (direct | plausible)) | (
            plausible & (err < step * np.sqrt(level)) & (angle < np.pi / 8)
        )
        kernel = gt.noiseModel.mEstimator.Cauchy.Create(2.795)
        for k in np.flatnonzero(valid):
            scale = np.sqrt(level) if local[k] else level
            std = max(sigma[k], sd / 3) * scale
            noise = gt.noiseModel.Diagonal.Sigmas(np.array([std, std, std / lever[k]]))
            loss = gt.noiseModel.Robust.Create(kernel, noise)
            graph.add(
                gt.BetweenFactorPose2(
                    int(u[k]), int(v[k]), gt.Pose2(*raw[k, 2:5]), loss
                )
            )
        params = gt.LevenbergMarquardtParams()
        params.setMaxIterations(25)
        values = gt.LevenbergMarquardtOptimizer(graph, values, params).optimize()
        poses = [values.atPose2(i) for i in range(n)]
        xy = np.array([p.x() + 1j * p.y() for p in poses])
        a = np.array([p.theta() for p in poses])
        result[f"step{level}"] = np.c_[xy.real, xy.imag, a]
        print(level, int(valid.sum()), int((valid & ~local).sum()), flush=True)
    np.savez(out / "sync.npz", **result)


if __name__ == "__main__":
    run(*sys.argv[1:])
