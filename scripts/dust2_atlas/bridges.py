"""Согласование нейронных окон и восстановление разрывов между опорными камерами."""

import itertools
import sys

import numpy as np
from common import D
from consensus import order
from scipy.spatial.transform import Rotation


def motions(method, n):
    votes = [[] for _ in range(n - 1)]
    for f in order(method):
        with np.load(f) as w:
            ids = w["ids"] // 8
            T = w["T"].astype(float)
        T[:, :3, :3]
        delta = np.linalg.inv(T[:-1]) @ T[1:]
        step = np.linalg.norm(delta[:, :3, 3], axis=1)
        if np.median(step) < 1e-8:
            continue
        delta[:, :3, 3] /= np.median(step)
        for k, r in zip(ids[:-1], delta, strict=True):
            votes[k].append(r)
    if not all(votes):
        raise ValueError(f"Нет всех окон {method}")
    mean = np.tile(np.eye(4), (n - 1, 1, 1))
    for j, w in enumerate(votes):
        w = np.array(w)
        mean[j, :3, :3] = Rotation.from_matrix(w[:, :3, :3]).mean().as_matrix()
        mean[j, :3, 3] = np.median(w[:, :3, 3], axis=0)
    return mean


def bridge(method):
    core = dict(np.load(D / "clean/sparse.npz"))
    n = len(list((D / "rgb").glob("*.png"))[::8])
    T = np.tile(np.eye(4), (n, 1, 1))
    anchor = np.zeros(n, bool)
    fix = core["ids"][core["valid"]] // 8
    T[fix, :3] = core["T"][core["valid"]]
    anchor[fix] = True
    valid = anchor.copy()
    scale = np.median(
        np.linalg.norm(np.diff(T[fix, :3, 3], axis=0), axis=1) / np.diff(fix)
    )
    d = motions(method, n)
    # Типичная длина шага в системе SfM. При поворотах допускается укорочение хорды.
    d[:, :3, 3] *= scale
    p = np.tile(np.eye(4), (n, 1, 1))
    for i, edge in enumerate(d):
        p[i + 1] = p[i] @ edge
    out = D / ("chain_" + method)
    out.mkdir(exist_ok=True)
    np.savez(
        out / "sparse.npz", ids=np.arange(n) * 8, T=p[:, :3], valid=np.ones(n, bool)
    )
    log = []
    for a, b in itertools.pairwise(fix):
        if b == a + 1:
            continue
        path = np.arange(a, b + 1)
        poses = T[a] @ np.linalg.inv(p[a]) @ p[path]
        err = Rotation.from_matrix(T[b, :3, :3] @ poses[-1, :3, :3].T).as_rotvec()
        offset = np.linalg.norm(T[b, :3, 3] - poses[-1, :3, 3]) / scale
        ok = np.linalg.norm(err) < 0.28 and offset < 0.42 + 0.07 * (b - a)
        log.append([a, b, offset, np.linalg.norm(err), int(ok)])
        if not ok:
            continue
        t = np.linspace(0, 1, len(path))
        Q = Rotation.from_rotvec(t[:, None] * err).as_matrix()
        poses[:, :3, :3] = Q @ poses[:, :3, :3]
        # Плавно распределить остаточное смещение по всем переходам.
        drift = np.einsum(
            "ijk,ik->ij",
            Rotation.from_rotvec((t[:-1] + t[1:])[:, None] * err * 0.5).as_matrix(),
            np.diff(poses[:, :3, 3], axis=0),
        )
        c = poses[0, :3, 3] + np.cumsum(drift, axis=0)
        poses[1:, :3, 3] = c + t[1:, None] * (T[b, :3, 3] - c[-1])
        T[path[1:-1]] = poses[1:-1]
        valid[path] = True
    out = D / ("bridge_" + method)
    out.mkdir(exist_ok=True)
    np.savez(
        out / "sparse.npz",
        ids=np.arange(n) * 8,
        T=T[:, :3],
        valid=valid,
        anchor=anchor,
        log=np.array(log),
    )
    print(method, len(log), valid.sum(), anchor.sum(), flush=True)


if __name__ == "__main__":
    for method in sys.argv[1:]:
        bridge(method)
