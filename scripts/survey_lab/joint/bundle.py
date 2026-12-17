"""Согласование поз и общих ориентиров с измерениями пикселей и глубин."""

import numpy as np
from rigid import adj, skew
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation
from vision import move


def observations(graph, refs, poses):
    from networkx.utils import UnionFind

    groups = UnionFind()
    for i, j, h in graph.edges(data=True):
        if i > j:
            i, j = j, i
        for a, b in h["matches"]:
            groups.union((i, a), (j, b))
    tracks = []
    for group in groups.to_sets():
        ids = sorted(group)
        if len({j for j, k in ids}) != len(ids):
            continue
        xyz = np.stack([move(refs[j][4][k], poses[j]) for j, k in ids])
        if np.max(np.linalg.norm(xyz - xyz.mean(0), axis=1)) < 0.12:
            tracks.append(ids)
    tracks.sort(key=lambda t: (-len(t), t[0]))
    counts = np.zeros(len(poses), int)
    obs = []
    points = []
    for track in tracks:
        if min(counts[j] for j, k in track) >= 20:
            continue
        xyz = []
        for j, k in track:
            x = refs[j][4][k]
            obs.append([j, len(points), *refs[j][2][k], x[2]])
            xyz.append(move(x, poses[j]))
            counts[j] += 1
        points.append(np.mean(xyz, axis=0))
    return (
        np.array(obs).reshape(-1, 5),
        np.array(points).reshape(-1, 3),
        [len(tracks), sum(map(len, tracks))],
    )


def edge_jacobian(r):
    """Производная [t, log R] по левому приращению преобразования ошибки."""
    J = np.tile(np.eye(6), (len(r), 1, 1))
    J[:, :3, 3:] = -skew(r[:, :3])
    w = r[:, 3:]
    W = skew(w)
    angle = np.linalg.norm(w, axis=1)
    c = 1 / 12 + angle**2 / 720
    mask = angle > 1e-3
    a = angle[mask]
    c[mask] = (1 - 0.5 * a / np.tan(0.5 * a)) / a**2
    J[:, 3:, 3:] += -0.5 * W + c[:, None, None] * (W @ W)
    return J


def optimize(
    graph,
    poses,
    K,
    anchors,
    obs=None,
    points=None,
    information=True,
    *,
    iterations=8,
    track_weight=1.0,
    trace=None,
    exact=False,
    use_depth=True,
):
    P = poses.copy()
    X = points.copy() if points is not None else np.empty((0, 3))
    n = 6 * len(P)
    size = n + 3 * len(X)
    pairs = sorted((min(i, j), max(i, j)) for i, j in graph.edges)
    if not pairs:
        return P, X
    a, b = np.array(pairs).T
    inv = np.linalg.inv(np.stack([graph[i][j]["T"] for i, j in pairs]))
    W = np.stack(
        [
            np.linalg.inv(np.linalg.cholesky(graph[i][j]["cov"]))
            if information
            else np.eye(6) / 0.025
            for i, j in pairs
        ]
    )
    free = np.ones(size, bool)
    free[(6 * np.array(anchors)[:, None] + np.arange(6)).ravel()] = False
    for _ in range(iterations):
        rows = []
        cols = []
        vals = []
        errors = []

        def block(error, terms, rows=rows, cols=cols, vals=vals, errors=errors):
            start = sum(len(e) for e in errors)
            errors.append(error.ravel())
            for index, J in terms:
                rows.append(
                    np.broadcast_to(
                        start + np.arange(error.size).reshape(error.shape)[:, :, None],
                        J.shape,
                    ).ravel()
                )
                cols.append(
                    np.broadcast_to(
                        index[:, None, None] + np.arange(J.shape[2]), J.shape
                    ).ravel()
                )
                vals.append(J.ravel())

        D = np.linalg.inv(P[a]) @ P[b]
        E = D @ inv
        r = np.c_[E[:, :3, 3], Rotation.from_matrix(E[:, :3, :3]).as_rotvec()]
        weight = W / np.sqrt(
            1 + np.sum((W @ r[:, :, None]) ** 2, axis=1, keepdims=True) / 9
        )
        if trace is not None:
            edge_cost = 9 * np.log1p(np.sum((W @ r[:, :, None]) ** 2, axis=1) / 9).sum()
            track_cost = 0.0
        derivative = weight @ edge_jacobian(r) if exact else weight
        block(
            (weight @ r[:, :, None])[:, :, 0],
            [(a * 6, -derivative), (b * 6, derivative @ np.stack([adj(t) for t in D]))],
        )
        if len(X):
            i, j = obs[:, :2].astype(int).T
            R = P[i, :3, :3].transpose(0, 2, 1)
            q = (R @ (X[j] - P[i, :3, 3])[:, :, None])[:, :, 0]
            z = q[:, 2].clip(0.1)
            pred = np.c_[q[:, :2] * K.diagonal()[:2] / z[:, None] + K[:2, 2], z]
            sigma = np.full_like(pred, 1.5)
            sigma[:, 2] = 0.008 + 0.002 * obs[:, 4] ** 2
            if not use_depth:
                sigma[:, 2] = np.inf
            e = (pred - obs[:, 2:]) / sigma
            if trace is not None:
                track_cost = 9 * np.log1p(np.sum(e * e, axis=1) / 9).sum()
            robust = np.sqrt(track_weight) / np.sqrt(1 + np.sum(e * e, axis=1) / 9)
            J = np.zeros((len(i), 3, 3))
            J[:, 0, 0] = K[0, 0] / z
            J[:, 1, 1] = K[1, 1] / z
            J[:, :2, 2] = -(pred[:, :2] - K[:2, 2]) / z[:, None]
            J[:, 2, 2] = 1
            J *= robust[:, None, None] / sigma[:, :, None]
            block(
                e * robust[:, None],
                [
                    (i * 6, np.concatenate([-J, J @ skew(q)], axis=2)),
                    (n + 3 * j, J @ R),
                ],
            )
        e = np.concatenate(errors)
        A = coo_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(len(e), size),
        ).tocsr()[:, free]
        H = (A.T @ A).tocsc()
        H.setdiag(H.diagonal() + 0.01)
        dx = np.zeros(size)
        dx[free] = spsolve(H, -(A.T @ e))
        step = dx[:n].reshape(-1, 6)
        P[:, :3, 3] += (P[:, :3, :3] @ step[:, :3, None])[:, :, 0]
        P[:, :3, :3] = P[:, :3, :3] @ Rotation.from_rotvec(step[:, 3:]).as_matrix()
        X += dx[n:].reshape(-1, 3)
        if trace is not None:
            trace.append(
                [
                    edge_cost,
                    track_cost,
                    edge_cost + track_weight * track_cost,
                    abs(dx).max(),
                ]
            )
        if abs(dx).max() < 1e-5:
            break
    return P, X
