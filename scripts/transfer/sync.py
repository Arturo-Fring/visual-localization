"""Два обхода согласуются по консенсусу преобразований. Защита от ложных замыканий."""

import sys

import gtsam as gt
import numpy as np
from workspace import ROOT


def wrap(x):
    return np.angle(np.exp(1j * x))


def integrate(raw, stats, walls):
    n = len(walls)
    u, v = raw[:, :2].T.astype(int)
    # Отсутствующие связи дополняются только для инициализации и слабой регуляризации.
    delta = raw[:, 2] + 1j * raw[:, 3]
    speed = np.median(abs(delta[v == u + 1]))
    ok = (v == u + 1) & (v != n // 2) & (abs(abs(delta) - speed) < speed / 2)
    src = u[ok]
    yaw = np.interp(np.arange(n - 1), src, raw[ok, 4])
    shift = np.interp(np.arange(n - 1), src, delta[ok])
    connected = np.isin(np.arange(n - 1), src)
    phase = np.r_[0, np.cumsum(yaw)]
    # Один и тот же базис помещения наблюдается с неопределённостью в четверть оборота.
    # Концентрируем четырёхкратный угол в окне вокруг каждого наблюдения.
    combined = walls * np.exp(4j * phase)
    for indices in np.array_split(np.arange(n), 2):
        section = combined[indices]
        width = max(3, round(2 / speed))
        smooth = np.convolve(section, np.ones(2 * width + 1), "same")
        correction = np.unwrap(np.angle(smooth)) / 4
        phase[indices] -= correction
    phase[n // 2 :] -= phase[n // 2]
    phase[: n // 2] -= phase[0]
    xy = np.r_[0, np.cumsum(shift * np.exp(1j * phase[:-1]))]
    xy[n // 2 :] -= xy[n // 2]
    # Голос за полное преобразование обхода, а не за гипотезу совпадения одиночной двери.
    cross = (u < n // 2) & (v >= n // 2)
    hits, total = stats.T
    valid = cross & (hits * 2 > total)
    theta = wrap(phase[u] + raw[:, 4] - phase[v])
    t = xy[u] + np.exp(1j * phase[u]) * delta - np.exp(1j * theta) * xy[v]
    idx = np.flatnonzero(valid)
    if not len(idx):
        raise ValueError("Нет межпроходных опор")
    best = 0
    for k in idx:
        vote = xy[u[idx]] + np.exp(1j * phase[u[idx]]) * delta[idx]
        diff = np.abs(xy[v[idx]] * np.exp(1j * theta[k]) + t[k] - vote)
        score = np.sum(
            np.maximum(0, 1 - (diff * speed) ** 2) * np.cos(theta[k] - theta[idx])
        )
        if score > best:
            chosen = k
            best = score
    xy[n // 2 :] = xy[n // 2 :] * np.exp(1j * theta[chosen]) + t[chosen]
    phase[n // 2 :] += theta[chosen]
    return xy, phase, connected


def solve(site, refine, *, regular=False):
    path = ROOT / "atlas" / site / "metric"
    raw = np.load(path / "measured.npz")["edges"]
    check = np.load(path / "verify.npz")
    walls = check["walls"]
    hits, total = check["stats"].T
    xy, phase, connected = integrate(raw, check["stats"], walls)
    n = len(xy)
    values = gt.Values()
    for i, (p, a) in enumerate(zip(xy, phase, strict=True)):
        values.insert(i, gt.Pose2(p.real, p.imag, a))
    prior = gt.Values(values)
    record = {"initial": np.c_[xy.real, xy.imag, phase]}
    u, v = raw[:, :2].T.astype(int)
    delta = raw[:, 2] + 1j * raw[:, 3]
    angle = raw[:, 4]
    sigma = raw[:, 6].clip(0.01) / np.sqrt(raw[:, 5])
    # Шкалы устойчивой функции потерь понижаются с уменьшением неопределённости карты.
    for scale in (20.0, 5.0, 1.0):
        graph = gt.NonlinearFactorGraph()
        graph.add(
            gt.PriorFactorPose2(
                0, values.atPose2(0), gt.noiseModel.Isotropic.Sigma(3, 1e-5)
            )
        )
        kernel = gt.noiseModel.mEstimator.Cauchy.Create(2.795)
        err = np.abs((xy[v] - xy[u]) * np.exp(-1j * phase[u]) - delta)
        residual = abs(wrap(phase[v] - phase[u] - angle))
        direct = (v - u == 1) & (v != n // 2) & connected[u]
        valid = direct | (
            (hits * 2 > total) & (err < np.sqrt(scale)) & (residual < np.deg2rad(22.5))
        )
        for k in np.flatnonzero(valid):
            sig = sigma[k] * scale
            noise = gt.noiseModel.Diagonal.Sigmas(
                np.array([sig, sig, sig / max(raw[k, 7], 0.1)])
            )
            loss = (
                gt.noiseModel.mEstimator.Huber.Create(2.795)
                if refine and direct[k]
                else kernel
            )
            robust = gt.noiseModel.Robust.Create(loss, noise)
            graph.add(
                gt.BetweenFactorPose2(
                    int(u[k]), int(v[k]), gt.Pose2(*raw[k, 2:5]), robust
                )
            )
        for i in np.flatnonzero(~connected):
            i = int(i)
            if i + 1 == n // 2:
                continue
            noise = gt.noiseModel.Diagonal.Sigmas(np.array([0.15, 0.15, 0.1]))
            base = prior if refine else values
            graph.add(
                gt.BetweenFactorPose2(
                    i, i + 1, base.atPose2(i).between(base.atPose2(i + 1)), noise
                )
            )
        if regular:
            # Для обследования с приблизительно одинаковым шагом. Длина и разброс
            # оцениваются по самим измерениям. Нет связи между разными проходами.
            dist = abs(delta[(v == u + 1) & (v != n // 2)])
            length = float(np.median(dist))
            deviation = 1.4826 * np.median(abs(dist - length))
            noise = gt.noiseModel.Isotropic.Sigma(1, max(deviation, np.median(sigma)))
            for i in range(n - 1):
                if i + 1 != n // 2:
                    graph.add(gt.RangeFactorPose2(i, i + 1, length, noise))
        params = gt.LevenbergMarquardtParams()
        params.setMaxIterations(35)
        values = gt.LevenbergMarquardtOptimizer(graph, values, params).optimize()
        poses = [values.atPose2(i) for i in range(n)]
        xy = np.array([p.x() + 1j * p.y() for p in poses])
        phase = np.array([p.theta() for p in poses])
        print(site, scale, valid.sum(), np.ptp(xy.real), np.ptp(xy.imag), flush=True)
        record["step" + str(int(scale))] = np.c_[xy.real, xy.imag, phase]
    np.savez(path / ("stable.npz" if refine else "sync.npz"), **record)


if __name__ == "__main__":
    for s in sys.argv[2:]:
        solve(s, sys.argv[1] == "stable")
