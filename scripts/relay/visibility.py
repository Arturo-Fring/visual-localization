"""Проверка ребра по свободному лучу. Не используем точек запросов или истинных поз."""

import cv2
import numpy as np
from visual import ROOT, rig


def sample():
    k = np.load(ROOT / "K.npy")
    ys, xs = np.mgrid[6:360:12, 6:480:12]
    p = np.c_[xs.ravel(), ys.ravel(), np.ones(xs.size)]
    rays = p @ np.linalg.inv(k).T
    dirs = np.stack([rays @ rig(i) for i in range(6)])
    paths = sorted((ROOT / "world").glob("?????.png"))
    z = []
    color = []
    for f in paths:
        z.append(np.load(f.with_suffix(".npy"), mmap_mode="r")[ys, xs].ravel().copy())
        color.append(cv2.imread(str(f), 0)[ys, xs].ravel())
    z = np.array(z).reshape(-1, 6, len(p))
    points = (dirs[None] * z[:, :, :, None]).reshape(-1, len(p) * 6, 3)
    np.savez(
        ROOT / "tiles.npz",
        p=points.astype("f"),
        z=z.astype("f"),
        l=np.array(color).reshape(z.shape),
    )


def check():
    a = dict(np.load(ROOT / "tiles.npz"))
    x = a["p"][:, ::3]
    # Ближайшие поверхности чужой станции. Индекс по направлениям без поз из симулятора.
    from scipy.spatial import cKDTree

    r = np.linalg.norm(x, axis=2)
    unit = x / r[:, :, None]
    tree = cKDTree(unit[0])
    e = np.load(ROOT / "links.npz")["edges"]
    i, j = e[:, :2].T.astype(int)
    ang = e[:, 2]
    t = e[:, 3:6]
    c, s = np.cos(ang), np.sin(ang)
    R = np.zeros((len(e), 3, 3), "f")
    R[:, 0, 0] = R[:, 1, 1] = c
    R[:, 0, 1] = -s
    R[:, 1, 0] = s
    R[:, 2, 2] = 1

    def evidence(i, j, R, t):
        out = []
        for start in range(0, len(e), 256):
            row = slice(start, start + 256)
            p = x[j[row]] @ R[row].transpose(0, 2, 1) + t[row, None]
            d = np.linalg.norm(p, axis=2)
            delta, k = tree.query(p / np.maximum(d[:, :, None], 0.01))
            rr = r[i[row, None], k]
            valid = (delta < 0.06) & (r[j[row]] < 16) & (d < 16) & (d > 0.15)
            # Учитываем угол между лучами при оценке поперечной погрешности.
            diff = (rr - d) / (0.05 + (0.04 + delta) * d)
            agree = (np.abs(diff) < 1) & valid
            conflict = (diff > 1) & valid
            out.append(np.c_[agree.sum(1), conflict.sum(1), valid.sum(1)])
        return np.vstack(out)

    f = evidence(i, j, R, t)
    g = evidence(j, i, R.transpose(0, 2, 1), -np.einsum("bij,bi->bj", R, t))
    np.save(ROOT / "checks.npy", np.c_[f, g])


if __name__ == "__main__":
    cv2.setNumThreads(1)
    if not (ROOT / "tiles.npz").exists():
        sample()
    check()
