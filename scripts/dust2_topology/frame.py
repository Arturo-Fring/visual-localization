"""Локальная система карты и оценка масштаба по номинальной высоте установки."""

import os
from pathlib import Path

import numpy as np

D = Path(os.environ.get("MOTION_ROOT", ".lab/dust2/motion"))

H = Path(".lab/dust2/topology") / D.name
CELL = 0.10
HALF = 0.426


def next_cells(values, axis):
    """Сосед по положительному направлению оси. За границей карты нет прохода."""
    out = np.full_like(values, -1)
    view = np.moveaxis(out, axis, 0)
    view[:-1] = np.moveaxis(values, axis, 0)[1:]
    return out


def depth(i):
    with np.load(D / "z_refine_pix" / f"depth{i:05}.npz") as f:
        return f["z"].astype("f"), f["conf"].astype("f")


def rays():
    # Для построения и проверки графа калибровка камеры не нужна.
    from common import K

    y, x = np.mgrid[:252, :336]
    grid = (np.stack([x, y], axis=-1) + 0.5) / 0.7 - 0.5
    return np.dstack([grid, np.ones_like(x)]) @ np.linalg.inv(K).T


def build():
    pose = np.load(D / "bridge_pix/sparse.npz")
    t = pose["T"][pose["valid"]]
    ids = pose["ids"][pose["valid"]]
    anchor = pose["anchor"][pose["valid"]]
    _, _, v = np.linalg.svd(t[anchor, :, 0], full_matrices=False)
    up = v[-1] * np.sign(-np.median(t[anchor, :, 1] @ v[-1]))
    a = t[0, :, 0].copy()
    a -= up * (a @ up)
    a /= np.linalg.norm(a)
    basis = np.stack([a, np.cross(up, a), up], axis=1)
    rot = basis.T @ t[:, :, :3]
    bottom = rays()[220:, 56:-56]
    height = []
    for i, r in zip(ids, rot, strict=True):
        z, _ = depth(i)
        h = -(bottom @ r[2]) * z[220:, 56:-56]
        height.append(np.median(h[h > 0]))
    scale = 0.55 / np.median(np.array(height)[anchor])
    xyz = t[:, :, 3] @ basis * scale
    center = np.median(xyz, axis=0)
    xyz -= center
    origin = np.floor(xyz[:, :2].min(0)) - 4
    shape = np.ceil((xyz[:, :2].max(0) + 4 - origin) / CELL).astype(int)
    np.savez(
        H / "frame.npz",
        xyz=xyz,
        rot=rot,
        ids=ids,
        anchor=anchor,
        origin=origin,
        shape=shape,
        basis=basis,
        center=center,
        scale=scale,
        height=np.array(height) * scale,
    )
    print(
        D.name,
        shape,
        scale,
        np.percentile(np.array(height) * scale, [10, 50, 90]),
        flush=True,
    )


class Map:
    def __init__(self):
        self.__dict__.update(dict(np.load(H / "frame.npz")))
        self.shape = tuple(self.shape)
        self.xy = np.indices(self.shape).reshape(2, -1).T * CELL + self.origin
        self.xy = self.xy.reshape(*self.shape, 2)

    def metric(self, c):
        return np.array(c) @ self.basis * self.scale - self.center

    def cell(self, xy):
        return np.rint((xy - self.origin) / CELL).astype(int)

    def angle(self):
        return np.arctan2(self.rot[:, 1, 2], self.rot[:, 0, 2])


if __name__ == "__main__":
    build()
