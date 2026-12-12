"""Граф относительных движений. Никаких внешних поз и размеров сцены."""

import sys

import numpy as np
from common import D
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve


def wrap(x):
    return np.arctan2(np.sin(x), np.cos(x))


def view(T):
    # Горизонтальные оси камер определяют вертикаль даже на прямом участке.
    R = T[:, :3, :3]
    _, _, V = np.linalg.svd(R[:, :, 0], full_matrices=False)
    up = V[-1] * np.sign(-np.median(R[:, :, 1] @ V[-1]))
    if np.median(-R[:, :, 1] @ up) < 0.9:
        up = -np.median(R[:, :, 1], axis=0)
        up /= np.linalg.norm(up)
    a = np.cross(up, R[0, :, 0])
    a /= np.linalg.norm(a)
    B = np.stack([a, np.cross(up, a), up], axis=1)
    C = T[:, :3, 3] @ B
    rot = B.T @ R
    return C, rot, np.arctan2(rot[:, 1, 2], rot[:, 0, 2]), B


def spin(x, phi):
    a, b = np.cos(phi), np.sin(phi)
    return np.c_[a * x[:, 0] - b * x[:, 1], b * x[:, 0] + a * x[:, 1]]


def relative(C, y, i, j):
    return np.c_[spin(C[j, :2] - C[i, :2], -y[i]), wrap(y[j] - y[i])]


def order(method):
    return sorted((D / method).glob("[0-9][0-9][0-9][0-9].npz"))


def odom(method, n):
    votes = [[] for _ in range(n - 1)]
    for f in order(method):
        with np.load(f) as w:
            ids = w["ids"] // 8
            T = w["T"]
        c, _, y, _ = view(T)
        d = relative(c, y, np.arange(8), np.arange(1, 9))
        # Номинальный перенос в окне в единицах медианного шага.
        lengths = np.linalg.norm(d[:, :2], axis=1)
        if np.median(lengths) < 1e-8:
            continue
        d[:, :2] /= np.median(lengths)
        for k, r in zip(ids[:-1], d):
            votes[k].append(r)
    result = np.array([np.median(v, axis=0) for v in votes])
    result[:, :2] /= np.maximum(1, np.linalg.norm(result[:, :2], axis=1) / 1.2)[:, None]
    return result


def solve(init, i, j, d, weights, cut):
    # Устойчивая оптимизация в SE(2) с аналитическим якобианом. Первую позу фиксируем.
    n = len(init)
    x = init.copy()
    row = np.arange(len(i)) * 3
    rows = np.r_[row, row, row, row + 1, row + 1, row + 1, row + 2, row + 2]
    cols = np.r_[
        3 * i, 3 * j, 3 * i + 2, 3 * i + 1, 3 * j + 1, 3 * i + 2, 3 * i + 2, 3 * j + 2
    ]
    unit = np.ones(len(i))
    for iteration in range(32):
        delta = spin(d[:, :2], x[i, 2])
        r = x[j] - x[i]
        r[:, :2] -= delta
        r[:, 2] = wrap(r[:, 2] - d[:, 2]) * 4
        vals = np.r_[
            -unit, unit, delta[:, 1], -unit, unit, -delta[:, 0], -4 * unit, 4 * unit
        ]
        jac = coo_matrix((vals, (rows, cols)), shape=(len(i) * 3, n * 3)).tocsr()[:, 3:]
        scale = max(1.0, 4 - iteration * 0.3)
        w = weights / np.sqrt(1 + (np.linalg.norm(r, axis=1) / (cut * scale)) ** 2)
        jt = jac.T @ diags(w.repeat(3))
        normal = jt @ jac
        normal.setdiag(normal.diagonal() + 1e-7)
        dx = spsolve(normal, -jt @ r.ravel()).reshape(-1, 3)
        x[1:] += dx
        if iteration > 12 and abs(dx).max() < 1e-5:
            break
    return x


def hybrid(base, method, tag):
    a = dict(np.load(D / base / "sparse.npz"))
    T = a["T"]
    idx = a["ids"] // 8
    n = len(list((D / "rgb").glob("*.png"))[::8])
    c, R, y, B = view(T)
    delta = relative(c, y, np.arange(len(y) - 1), np.arange(1, len(y)))
    step = np.median(np.linalg.norm(delta[:, :2], axis=1) / np.diff(idx))
    c /= step
    d = odom(method, n)
    # Калибровка масштаба движения сети по согласным соседним камерам.
    adj = np.where(np.diff(idx) == 1)[0]
    v = delta[adj, :2] / step
    u = d[idx[adj], :2]
    good = (np.linalg.norm(v - u, axis=1) < 0.27) & (np.linalg.norm(u, axis=1) > 0.55)
    if good.any():
        d[:, :2] *= np.median(
            np.linalg.norm(v[good], axis=1) / np.linalg.norm(u[good], axis=1)
        )
    # Ограничения SfM взвешены числом общих треков и длиной базиса.
    _, tr = np.unique(a["track"], return_inverse=True)
    incidence = coo_matrix(
        (np.ones(len(tr)), (a["view"], tr)), shape=(len(y), tr.max() + 1)
    ).tocsr()
    cov = (incidence @ incidence.T).tocoo()
    p, q = cov.row, cov.col
    dist = np.linalg.norm(c[p] - c[q], axis=1)
    use = (q > p) & (cov.data >= 24) & (dist < 8) & (dist < 1.38 * (idx[q] - idx[p]))
    p, q = p[use], q[use]
    weights = np.minimum(8, cov.data[use] / 20) / (1 + (dist[use] / 3) ** 2)
    # Близкие кадры с правдоподобным сдвигом удерживают форму в малотекстурных зонах.
    local = relative(c, y, adj, adj + 1)
    sel = (np.linalg.norm(local - d[idx[adj]], axis=1) < 0.42) & (
        np.linalg.norm(local[:, :2], axis=1) > 0.48
    )
    sa = adj[sel]
    i = np.r_[np.arange(n - 1), idx[p], idx[sa]]
    j = np.r_[np.arange(1, n), idx[q], idx[sa + 1]]
    edges = np.vstack([d, relative(c, y, p, q), local[sel]])
    weights = np.r_[np.ones(n - 1), weights, np.full(len(sa), 10.0)]
    cut = np.r_[np.full(n - 1, 0.24), np.full(len(p), 0.07), np.full(len(sa), 0.1)]
    init = np.stack(
        [
            np.interp(np.arange(n), idx, values)
            for values in (c[:, 0], c[:, 1], np.unwrap(y))
        ],
        axis=1,
    )
    x = solve(init, i, j, edges, weights, cut)
    change = x[idx, 2] - y
    ca, si = np.cos(change), np.sin(change)
    M = np.tile(np.eye(3), (len(idx), 1, 1))
    M[:, 0, 0] = M[:, 1, 1] = ca
    M[:, 0, 1] = -si
    M[:, 1, 0] = si
    old = T[:, :, 3].copy()
    new = np.c_[x[idx, :2], c[:, 2]] * step
    T[:, :, :3] = M @ R
    T[:, :, 3] = new
    v = a["view"]
    a["xyz"] = np.einsum("nij,nj->ni", M[v], (a["xyz"] - old[v]) @ B) + new[v]
    folder = D / tag
    folder.mkdir(exist_ok=True)
    np.savez(folder / "sparse.npz", **a)
    np.savez(
        folder / "edges.npz",
        i=i,
        j=j,
        weights=weights,
        measure=edges,
        before=init,
        after=x,
    )
    print(
        tag,
        len(p),
        len(sa),
        np.percentile(np.linalg.norm(np.diff(x[:, :2], axis=0), axis=1), [5, 50, 95]),
    )


if __name__ == "__main__":
    hybrid(*sys.argv[1:])
