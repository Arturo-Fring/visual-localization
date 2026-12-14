"""Доступ к признакам камер без доступа к контрольным позам."""

import itertools
from pathlib import Path

import numpy as np

ROOT = Path(".lab/relay")


def batches(name):
    for path in sorted((ROOT / "features" / name).glob("????.npz")):
        with np.load(path) as a:
            yield dict(a)


def read(name, keys):
    parts = [{k: b[k] for k in keys} for b in batches(name)]
    return {k: np.concatenate([b[k] for b in parts]) for k in keys}


def rows(name):
    for b in batches(name):
        edges = np.r_[0, np.cumsum(b["counts"])]
        for i, (l, r) in enumerate(itertools.pairwise(edges)):
            yield b["vec"][i], b["p"][l:r], b["d"][l:r]


def rig(i):
    # Относительная калибровка шести объективов, без глобального азимута.
    yaw = (i % 6) * np.pi / 3
    c, s = np.cos(yaw), np.sin(yaw)
    a, b = np.cos(0.035), np.sin(0.035)
    return np.array([[s, -c, 0], [-c * b, -s * b, -a], [a * c, a * s, -b]])


def reference():
    data = read("world", ["vec", "p", "counts", "z", "hashes"])
    K = np.load(ROOT / "K.npy")
    rays = np.c_[data["p"], np.ones(len(data["p"]))] @ np.linalg.inv(K).T
    rays *= data["z"][:, None]
    offsets = np.r_[0, np.cumsum(data["counts"])]
    for i, (l, r) in enumerate(itertools.pairwise(offsets)):
        rays[l:r] = rays[l:r] @ rig(i)
    return data["vec"], rays.astype("f"), offsets, K


def rotation(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class Pose:
    """Отображение из локального базиса B в локальный базис A."""

    def __init__(self, yaw=0.0, t=(0.0, 0.0, 0.0)):
        self.yaw = yaw
        self.r = rotation(yaw)
        self.t = np.asarray(t)

    def __call__(self, p):
        return p @ self.r.T + self.t

    def inv(self):
        return Pose(-self.yaw, -self.t @ self.r)

    def compose(self, other):
        return Pose(self.yaw + other.yaw, self(other.t))
