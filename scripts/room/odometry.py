"""Локальная согласованность измерений. Фаза обхода и длительность шага не задаются."""

import sys

import numpy as np
from room_data import ROOT, link
from scipy import sparse
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.linalg import spsolve


def wrap(phi):
    return np.angle(np.exp(1j * phi))


def difference(u, v, n):
    i = np.arange(len(u))
    return sparse.csr_matrix(
        (np.r_[-np.ones(len(u)), np.ones(len(u))], (np.r_[i, i], np.r_[u, v])),
        shape=(len(i), n),
    )


def smooth(n, u, v, value, weight, initial, scale, prior, angular=False):
    # Приращения с переменными длинами баз, дискретный интеграл по короткому окну.
    ii, jj = np.where(np.arange(16)[None, :] < (v - u)[:, None])
    a = sparse.csr_matrix((np.ones(len(ii)), (ii, u[ii] + jj)), shape=(len(u), n - 1))
    seq = np.arange(n - 2)
    d = difference(seq, seq + 1, n - 1)
    reg = d.T @ d
    x = initial.copy()
    for _ in range(8):
        error = value - a @ x
        if angular:
            error = wrap(error)
        c = weight / (1 + abs(error / scale) ** 2)
        h = a.T @ sparse.diags(c)
        # В участках без совпадений действует слабая гладкость, не фиксация скорости.
        x += spsolve(h @ a + prior * reg, h @ error - prior * (reg @ x))
    return x


def local(raw, walls, prior):
    n = len(walls)
    u, v = raw[:, :2].T.astype(int)
    z = raw[:, 2] + 1j * raw[:, 3]
    speed = np.median(abs(z[v == u + 1]))
    use = (v - u <= 16) & (abs(z) < (v - u) * speed * 1.6) & (raw[:, 7] > 0)
    if prior in ("axis", "seed"):
        use &= abs(raw[:, 4]) <= np.deg2rad(40) * (v - u)
    u, v, z = u[use], v[use], z[use]
    q = raw[use]
    direct = (v == u + 1) & (abs(z) > speed * 0.5)
    certainty = q[:, 5] / (np.maximum(q[:, 6], 0.01) ** 2)
    certainty = certainty / np.median(certainty[direct])
    init = np.interp(np.arange(n - 1), u[direct], q[direct, 4])
    noise = np.maximum(0.01, q[:, 6]) / np.maximum(0.1, q[:, 7])
    rate = smooth(
        n,
        u,
        v,
        q[:, 4],
        certainty * np.minimum(q[:, 7], 2) ** 2,
        init,
        noise,
        0.1,
        True,
    )
    if prior != "cycle":
        # Геометрическая точность единичной пары зависит от базы и числа наблюдений.
        # Нельзя штрафовать повороты той же гладкостью, что и прямолинейное движение.
        rate = smooth(
            n,
            u,
            v,
            q[:, 4],
            certainty * np.minimum(q[:, 7], 2) ** 2,
            init,
            noise,
            0.0001,
            True,
        )
        diff = wrap(-np.diff(np.angle(walls)) - 4 * rate) / 4
        confidence = np.minimum(abs(walls[:-1]), abs(walls[1:]))
        missing = np.ones(n - 1, bool)
        missing[u[direct]] = False
        use = missing & (confidence > np.median(abs(walls)) * 0.25)
        rate[use] += diff[use]
    if prior == "seed":
        reliable = abs(rate) < np.deg2rad(40)
        rate = np.interp(np.arange(n - 1), np.flatnonzero(reliable), rate[reliable])
    phase = np.r_[0, np.cumsum(rate)]
    # Изменение общей ориентации стен в базисе первого кадра должно быть медленным.
    field = walls * np.exp(4j * phase)
    width = max(2, 1 / speed)
    axis = gaussian_filter1d(field, width)
    correction = np.unwrap(np.angle(axis)) / 4
    if prior == "axis":
        # Когда стен нет, фаза четвёртой гармоники неопределённа.
        # Продолжаем азимут по визуальной одометрии до новой надёжной опоры.
        axis = gaussian_filter1d(field, 2 * width)
        valid = abs(axis) > np.median(abs(walls)) * 0.25
        if not valid.any():
            raise ValueError("Нет устойчивой ориентации стен")
        correction = np.interp(
            np.arange(n), np.flatnonzero(valid), np.unwrap(np.angle(axis[valid])) / 4
        )
    if prior == "seed":
        # Ищем медленно меняющийся азимут на окружности с отбрасыванием одиночных ложных кварталов.
        angle = np.angle(field.sum())
        for _ in range(8):
            resid = wrap(np.angle(field) - angle)
            weight = abs(field) * np.maximum(0, np.cos(resid))
            angle = angle + gaussian_filter1d(weight * resid, 2 * width) / np.maximum(
                gaussian_filter1d(weight, 2 * width), 1
            )
        correction = angle / 4
    yaw = phase - correction
    world = z * np.exp(1j * yaw[u])
    vel = np.interp(np.arange(n - 1), u[direct], z[direct]) * np.exp(1j * yaw[:-1])
    step = smooth(n, u, v, world, certainty, vel, np.maximum(q[:, 6] * 2, 0.04), 0.12)
    xy = np.r_[0, np.cumsum(step)]
    return np.c_[xy.real, xy.imag, yaw, phase, abs(axis)], speed


def solve(mode, site, variant="turn"):
    src = ROOT / mode / "atlas" / site
    folder = src / "metric"
    edges = np.load(folder / "measured.npz")["edges"]
    walls = np.load(folder / "verify.npz")["walls"]
    n = len(walls) // 2
    poses = []
    for offset in (0, n):
        sel = (edges[:, 0] >= offset) & (edges[:, 1] < offset + n)
        q = edges[sel]
        q[:, :2] -= offset
        p, speed = local(q, walls[offset : offset + n], variant)
        poses.append(p)
    poses = np.vstack(poses)
    # Вычисляем общее преобразование второго обхода только по визуальным замыканиям.
    u, v = edges[:, :2].T.astype(int)
    xy = poses[:, 0] + 1j * poses[:, 1]
    yaw = poses[:, 2].copy()
    sel = (u < n) & (v >= n)
    a, b = u[sel], v[sel]
    z = edges[sel]
    theta = wrap(yaw[a] + z[:, 4] - yaw[b])
    # Каждая пара голосует за сдвиг, ориентации двух баз уже согласованы до четверти оборота.
    delta = xy[a] + np.exp(1j * yaw[a]) * (z[:, 2] + 1j * z[:, 3])
    best = 0
    for angle in np.arange(4) * np.pi / 2:
        mask = abs(wrap(theta - angle)) < np.pi / 8
        if not mask.any():
            continue
        t = delta[mask] - np.exp(1j * angle) * xy[b[mask]]
        from scipy.spatial import cKDTree

        pts = np.c_[t.real, t.imag]
        tree = cKDTree(pts)
        count = tree.query_ball_point(pts, r=2.0, return_length=True)
        if count.max() > best:
            best = count.max()
            center = t[count.argmax()]
            near = abs(t - center) < 2.0
            shift = np.median(t.real[near]) + 1j * np.median(t.imag[near])
            turn = angle
    if not best:
        raise ValueError("Не найдены перекрывающиеся участки")
    print(mode, site, "голоса", best, len(a), "поворот", turn, flush=True)
    xy[n:] = xy[n:] * np.exp(1j * turn) + shift
    yaw[n:] += turn
    out = ROOT / (mode + "_" + variant) / "atlas" / site
    dest = out / "metric"
    dest.mkdir(exist_ok=True, parents=True)
    for k in ("depth", "rgb", "K.npy", "keys", "loops", "appearance.npz"):
        link(out / k, src / k)
    for f in ("measured.npz", "backproject.npz", "verify.npz"):
        link(dest / f, folder / f)
    np.savez(
        dest / "seed.npz", poses=np.c_[xy.real, xy.imag, yaw], local=poses, speed=speed
    )
    np.savez(dest / "sync.npz", step1=np.c_[xy.real, xy.imag, yaw])


if __name__ == "__main__":
    solve(*sys.argv[1:])
