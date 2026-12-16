"""Relay correspondence graph adapted to arbitrary sensor roll. Audit fixed proposals."""

import time

import numpy as np
from bank import load
from build import register
from evaluate import truth
from evidence import write
from scipy.spatial.distance import cdist
from vision import angle, match, move


def spectral(a, b):
    x, d = a
    y, e = b
    i, j = match(d, e).T
    if len(i) < 9:
        return None
    p, q = x[i], y[j]
    dx = cdist(p, p)
    dy = cdist(q, q)
    s = 0.015 + 0.011 * (np.linalg.norm(p, axis=1) + np.linalg.norm(q, axis=1))
    adj = np.maximum(1 - (dx - dy) ** 2 / (s[:, None] ** 2 + s[None, :] ** 2), 0) * (
        dx > 0.08
    )
    graph = (adj @ adj) * adj
    w = (d[i] * e[j]).sum(1)
    for _ in range(5):
        w = graph @ w
        w /= max(w.max(), 1e-10)
    T = np.eye(4)
    for _ in range(3):
        if (w > 0).sum() < 8:
            return None
        w = w / w.sum()
        u, v = w @ p, w @ q
        L, _, R = np.linalg.svd(((p - u) * w[:, None]).T @ (q - v))
        L[:, -1] *= np.sign(np.linalg.det(L @ R))
        T[:3, :3] = L @ R
        T[:3, 3] = u - T[:3, :3] @ v
        w = np.maximum(1 - (np.linalg.norm(move(q, T) - p, axis=1) / 0.09) ** 2, 0)
    n = int(sum(w > 0))
    if n < 8 or n < 0.12 * len(i):
        return None
    return T, n


def audit(site, variant):
    f, m, refs, _ = load(site, variant, "base")
    means = np.array([r[3].mean(0) for r in refs])
    means -= means.mean(0)
    means /= np.linalg.norm(means, axis=1, keepdims=True).clip(0.0001)
    loops = {
        tuple(sorted((i, int(j))))
        for i, sim in enumerate(means @ means.T)
        for j in np.argsort(-sim)[:9]
        if abs(i - j) > 4
    }
    pairs = [(i, i + 1) for i in range(len(refs) - 1)] + sorted(loops)
    results = {}
    for tag in ("pnp", "spectral"):
        start = time.perf_counter()
        selected = []
        for i, j in pairs:
            a, b = [(refs[k][4], refs[k][3]) for k in (i, j)]
            r = register(a, b, f.K) if tag == "pnp" else spectral(a, b)
            if r and (j - i == 1 or r[1] >= 15):
                selected.append((i, j, r[0]))
        elapsed = time.perf_counter() - start
        poses = truth(f, m["ids"])
        stats = {
            "seconds": elapsed,
            "near": [0, 0],
            "loops": [0, 0],
            "total": [len(refs) - 1, len(loops)],
        }
        for i, j, T in selected:
            delta = np.linalg.inv(poses[j]) @ poses[i] @ T
            wrong = np.linalg.norm(delta[:3, 3]) > 0.5 or angle(delta) > 20
            stats["near" if j - i == 1 else "loops"][int(wrong)] += 1
        results[tag] = stats
    print(site, results, flush=True)
    return results


if __name__ == "__main__":
    write(
        "spectral",
        {
            s: audit(s, "full" if s == "apartment_0" else "submaps")
            for s in ("apartment_0", "chess", "3_walking_xyz", "1_room", "office")
        },
    )
