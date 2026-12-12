"""Пути, калибровка и признаки. Нет доступа к оценочным позам."""

import os
from pathlib import Path

import cv2
import numpy as np
from features import local

D = Path(os.environ.get("MOTION_ROOT", ".lab/dust2/motion"))
K = np.load(D / "K.npy")


def name(i):
    return f"{i:05}.png"


def rgb(i, folder="rgb"):
    return cv2.cvtColor(cv2.imread(str(D / folder / name(i))), cv2.COLOR_BGR2RGB)


def key(i, folder="rgb"):
    path = D / (folder + "_keys" if folder != "rgb" else "keys") / f"{i:05}.npz"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        p, d = local(rgb(i, folder))
        np.savez(path, p=p, d=d)
        return p, d
    with np.load(path) as a:
        return a["p"], a["d"]


def sim3(src, dst, metric=False):
    """Метод Умэямы. Координаты хранятся строками."""
    a = src - src.mean(0)
    b = dst - dst.mean(0)
    u, _s, v = np.linalg.svd(a.T @ b)
    u[:, -1] *= np.sign(np.linalg.det(u @ v))
    r = u @ v
    scale = 1.0 if metric else ((a @ r) * b).sum() / (a * a).sum()
    return scale, r, dst.mean(0) - src.mean(0) @ r * scale


def apply(points, tr):
    s, r, t = tr
    return points @ r * s + t
