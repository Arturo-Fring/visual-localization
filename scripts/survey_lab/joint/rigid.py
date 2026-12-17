"""Оценка относительного движения в базисе левой камеры."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from vision import lift, match, move


def skew(x):
    a, b, c = np.moveaxis(x, -1, 0)
    z = a * 0
    return np.stack([z, -c, b, c, z, -a, -b, a, z], -1).reshape((*x.shape[:-1], 3, 3))


def pose(w, t):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(w).as_matrix()
    T[:3, 3] = t
    return T


def adj(T):
    R = T[:3, :3]
    return np.block([[R, skew(T[:3, 3]) @ R], [R * 0, R]])


def covariance(x, residual):
    # Левые возмущения, [метры, радианы]. Консервативный пол плюс ошибка дальности.
    J = np.concatenate([np.broadcast_to(np.eye(3), (len(x), 3, 3)), -skew(x)], axis=2)
    s = np.maximum(0.008 + 0.002 * np.square(x[:, 2]), residual / 1.54)
    A = (J / s[:, None, None]).reshape(-1, 6)
    return np.linalg.inv(A.T @ A + np.eye(6) * 1e-6) + np.diag(
        [0.003**2] * 3 + [0.0015**2] * 3
    )


def fit(x, y, w):
    w = w / np.maximum(w.sum(axis=-1, keepdims=True), 1e-12)
    p, q = w[..., None, :] @ x, w[..., None, :] @ y
    U, _, V = np.linalg.svd(np.swapaxes((x - p) * w[..., None], -1, -2) @ (y - q))
    U[..., :, -1] *= np.sign(np.linalg.det(U @ V))[..., None]
    R = U @ V
    return R, (p - q @ np.swapaxes(R, -1, -2))[..., 0, :]


def direct(a, b, noise=False):
    x, d = a[:2]
    y, e = b[:2]
    i, j = match(d, e).T
    if len(i) < 8:
        return
    p, q = x[i], y[j]
    # Минимальные тройки и фильтр попарного сохранения расстояний.
    rng = np.random.default_rng(42)
    idx = rng.integers(len(i), size=(384, 3))

    def lengths(X):
        return np.linalg.norm(X - np.roll(X, 1, axis=1), axis=2)

    u, v = lengths(p[idx]), lengths(q[idx])
    idx = idx[((abs(u - v) < 0.16) & (u > 0.055)).all(1)][:64]
    if not len(idx):
        return
    R, t = fit(p[idx], q[idx], np.ones(idx.shape))
    err = np.linalg.norm(q @ R.transpose(0, 2, 1) + t[:, None, :] - p, axis=2)
    s = (
        0.09
        if not noise
        else np.clip(0.04 + 0.004 * (p[:, 2] ** 2 + q[:, 2] ** 2), 0.045, 0.16)
    )
    cost = np.minimum((err / s) ** 2, 1)
    w = 1 - cost[cost.sum(1).argmin()]
    for _ in range(4):
        if (w > 0).sum() < 6:
            return
        R, t = fit(p, q, w)
        r = np.linalg.norm(q @ R.T + t - p, axis=1)
        w = np.maximum(1 - (r / s) ** 2, 0)
        if noise:
            w /= s**2
    keep = w > 0
    if keep.sum() < max(8, 0.12 * len(i)):
        return
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T, int(keep.sum()), float(np.median(r[keep])), np.c_[i[keep], j[keep]]


Y, X = np.mgrid[5:356:7, 5:476:7]
UV = np.c_[X.ravel(), Y.ravel()]


def sample(z, K):
    x = lift(UV, z, K)
    n = np.cross(
        lift(UV + [2, 0], z, K) - lift(UV - [2, 0], z, K),
        lift(UV + [0, 2], z, K) - lift(UV - [0, 2], z, K),
    )
    n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1e-8)
    return x, n


def project(q, z, K):
    r = q @ K.T
    i, j = np.rint(r[:, :2] / r[:, 2:].clip(0.01)).astype(int).T
    a, b = i.clip(0, 479), j.clip(0, 359)
    d = z[b, a]
    ok = (i == a) & (j == b) & (q[:, 2] > 0.25) & (q[:, 2] < 8) & (d > 0.25) & (d < 8)
    return a, b, d, ok


def evidence(T, one, two, K):
    z, g = one
    w, h = two
    p = lift(UV, w, K)
    q = move(p, T)
    i, j, d, ok = project(q, z, K)
    ok &= (p[:, 2] > 0.25) & (p[:, 2] < 8)
    r = q[:, 2] - d
    support = ok & (abs(r) < 0.065)
    color = np.abs(h[Y.ravel(), X.ravel()].astype(float) - g[j, i])
    return np.array(
        [
            ok.sum(),
            (ok & (r < -0.12)).sum(),
            support.sum(),
            (support & (color < 16)).sum(),
        ]
    )


def check(T, a, b, K):
    n, bad, good, rgb = evidence(T, a, b, K) + evidence(np.linalg.inv(T), b, a, K)
    return {
        "rays": int(n),
        "conflict": float(bad / max(n, 1)),
        "hit": float(good / max(n, 1)),
        "photo": float(rgb / max(n, 1)),
    }


def refine(T, one, two, K):
    # Проективный ICP в направлении нормалей с фотометрическим членом.
    z, g = one
    w, h = two
    p, _ = sample(w, K)
    valid = (p[:, 2] > 0.25) & (p[:, 2] < 8)
    v = UV[valid]
    p = p[valid]
    yy, xx = np.mgrid[:360, :480]
    xyz = np.stack(
        [(xx - K[0, 2]) * z / K[0, 0], (yy - K[1, 2]) * z / K[1, 1], z], axis=2
    ).astype("f")
    normal = np.cross(
        np.roll(xyz, 1, 1) - np.roll(xyz, -1, 1),
        np.roll(xyz, 1, 0) - np.roll(xyz, -1, 0),
    )
    normal /= np.linalg.norm(normal, axis=2, keepdims=True).clip(1e-8)
    for blur, gate in [(5, 0.36), (2, 0.15), (0.8, 0.065)]:

        def smooth(im, blur=blur):
            return cv2.GaussianBlur(im.astype("f"), (0, 0), blur)

        img = smooth(g)
        target = smooth(h)[v[:, 1], v[:, 0]]
        gy, gx = np.gradient(img)
        for _ in range(7):
            q = move(p, T)
            a, b, d, ok = project(q, z, K)
            ok &= abs(q[:, 2] - d) < gate
            if ok.sum() < 180:
                return
            a, b, x = a[ok], b[ok], q[ok]
            N = normal[b, a]
            r = (N * (x - xyz[b, a])).sum(1)
            u = x @ K.T
            u = u[:, :2] / x[:, 2:]
            du = u - np.c_[a, b]
            D = np.c_[gx[b, a], gy[b, a]]
            intensity = img[b, a] + (D * du).sum(1) - target[ok]
            grad = D * K.diagonal()[:2] / x[:, 2:]
            G = np.c_[grad, -(grad * x[:, :2]).sum(1) / x[:, 2]]
            scale = 0.0015
            J = np.vstack([np.c_[N, np.cross(x, N)], scale * np.c_[G, np.cross(x, G)]])
            e = np.r_[r, scale * intensity]
            W = 1 / (1 + (e / (gate * 0.18)) ** 2)
            A = J.T * W
            delta = -np.linalg.solve(A @ J + np.eye(6) * 0.02, A @ e)
            T = pose(delta[3:], delta[:3]) @ T
            if np.linalg.norm(delta) < 0.00015:
                break
    return T


def image(f, i):
    return f.depth(i), cv2.cvtColor(f.rgb(i), cv2.COLOR_BGR2GRAY)


def cells(p):
    return len(np.unique((p[:, 0] // 120) + 4 * (p[:, 1] // 120)))


def summary(a, res):
    _, n, r, m = res
    x = a[0][m[:, 0]]
    C = covariance(x, r)
    return {
        "n": n,
        "median": r,
        "cells": cells(a[2][m[:, 0]]),
        "sigma_t": float(np.sqrt(np.trace(C[:3, :3]))),
        "sigma_R": float(np.degrees(np.sqrt(np.trace(C[3:, 3:])))),
        "shape": float(np.linalg.svd(x - x.mean(0), compute_uv=False)[1] / np.sqrt(n)),
    }
