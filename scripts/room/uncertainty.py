"""Диспаратность и ошибка пикселя дают анизотропную ковариацию пространственного наблюдения."""

import os
import sys

import numpy as np
from room_data import ROOT, link


def adjust(a, b):
    # От b к a. Глубина шумит преимущественно по лучу. Не даём ей такой же вес, как поперечной координате.
    ok = (a[:, 0] > 0.2) & (b[:, 0] > 0.2) & (a[:, 0] < 12) & (b[:, 0] < 12)
    ix = np.flatnonzero(ok)
    if len(ix) < 4:
        return
    q = a[ix]
    r = b[ix]
    initial = seed(q, b[ix])
    if initial is None:
        # Нам нужен только старт. Ослабленная RANSAC до уточнения по ковариации.
        cv2.setRNGSeed(452)
        fit, _ = cv2.estimateAffinePartial2D(
            r[:, :2].copy(),
            q[:, :2].copy(),
            method=cv2.RANSAC,
            ransacReprojThreshold=0.15,
            maxIters=200,
            confidence=0.99,
        )
        if fit is None or abs(np.linalg.norm(fit[0, :2]) - 1) > 0.25:
            return
        x = np.r_[fit[:, 2], np.arctan2(fit[1, 0], fit[0, 0])]
    else:
        x = initial[0][:3].copy()

    # Производная X=(u-cx)B/d и Z=fB/d по d равна -p/d во всех трёх координатах.
    def cov(p):
        z = p[:, 0, None, None]
        return (z / focal) ** 2 * (
            np.eye(3) + np.einsum("ij,ik->ijk", p, p) * (0.5 / 0.2) ** 2
        )

    ca, cb = cov(q), cov(r)
    for scale in (4.0, 2.0, 1.0, 1.0, 1.0):
        c, s = np.cos(x[2]), np.sin(x[2])
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        y = r @ rot.T
        err = y + np.r_[x[:2], 0] - q
        mat = ca + rot @ cb @ rot.T
        inv = np.linalg.inv(mat)
        energy = np.einsum("ij,ijk,ik->i", err, inv, err)
        # 99% квантиль χ² с тремя степенями свободы.
        w = np.maximum(0, 1 - energy / (11.345 * scale**2)) ** 2
        if np.sum(w > 0) < 4:
            return
        jac = np.broadcast_to(np.eye(3), mat.shape).copy()
        jac[:, :, 2] = np.c_[-y[:, 1], y[:, 0], np.zeros(len(y))]
        jt = jac.transpose(0, 2, 1) @ inv * w[:, None, None]
        h = (jt @ jac).sum(0)
        if np.linalg.det(h) < 1e-10:
            return
        x -= np.linalg.solve(h, (jt @ err[:, :, None]).sum(0)).ravel()
    use = energy < 11.345
    n = int(use.sum())
    uncertainty = np.sqrt(np.diag(np.linalg.inv(h)))
    sigma = np.linalg.norm(uncertainty[:2]) / np.sqrt(2)
    if not np.isfinite(sigma) or sigma > 0.25:
        return
    return np.r_[x, n, sigma * np.sqrt(n), sigma / uncertainty[-1]], ix[use]


def run(mode, site):
    global seed, cv2, focal
    p = ROOT / mode / "atlas" / site
    v = mode + "_cov"
    dst = ROOT / v / "atlas" / site
    out = dst / "metric"
    out.mkdir(exist_ok=True, parents=True)
    for k in ("depth", "rgb", "K.npy", "keys", "loops", "appearance.npz"):
        link(dst / k, p / k)
    link(out / "backproject.npz", p / "metric/backproject.npz")
    os.environ["MOTION_ROOT"] = str(dst)
    import workspace

    workspace.ROOT = ROOT / v
    import depth_graph as dg

    seed = dg.transform
    cv2 = dg.cv2
    cv2.setNumThreads(1)
    focal = dg.K[0, 0]
    dg.transform = adjust
    dg.run(site)


if __name__ == "__main__":
    run(*sys.argv[1:])
