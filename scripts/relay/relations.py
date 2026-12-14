"""Ориентированные сообщения от одновременных и предыдущих гипотез."""

import sys
import time

import numpy as np
from links import graph
from visual import ROOT

PAD = 16


class Geometry:
    def __init__(self, g):
        self.adj = g
        n = len(g)
        self.r = np.full((n, n, 2), np.nan, dtype="f")
        self.t = np.zeros((n, n, 3), "f")
        for i, row in enumerate(g):
            for j, p in row.items():
                self.r[i, j] = p.r[:2, 0]
                self.t[i, j] = p.t

    def address(self, st, c):
        opts = self.adj[int(st)]
        keys = list(opts)
        i = np.argmin(np.linalg.norm(np.array([opts[j].t for j in keys]) - c, axis=1))
        return keys[i]

    def edges(self, left, right, dt):
        # Для узла i переводим координаты j в систему i. Нет связи — нет сообщения.
        a = left[:, :, 0].astype(int)[:, :, None]
        b = right[:, :, 0].astype(int)[:, None, :]
        co, si = np.moveaxis(self.r[a, b], -1, 0)
        valid = np.isfinite(co)
        t = self.t[a, b]

        def component(k):
            return right[:, None, :, k]

        x = co * component(3) - si * component(4) + t[:, :, :, 0] - left[:, :, None, 3]
        y = si * component(3) + co * component(4) + t[:, :, :, 1] - left[:, :, None, 4]
        z = component(5) + t[:, :, :, 2] - left[:, :, None, 5]
        yaw = np.arctan2(si, co) + component(6) - left[:, :, None, 6]
        d = np.sqrt(x * x + y * y + z * z)
        angle = np.abs(np.arctan2(np.sin(yaw), np.cos(yaw)))
        features = np.stack(
            [
                np.log1p(d * 10),
                np.log1p(angle * 10),
                np.exp(-0.5 * (d / 0.5) ** 2),
                np.exp(-0.5 * (angle / 0.3) ** 2),
                a == b,
                component(1) == left[:, :, None, 1],
                np.log1p(d / dt[:, None, None]),
                np.broadcast_to(dt[:, None, None], d.shape),
            ],
            -1,
        )
        return np.nan_to_num(features).astype("f"), valid


def unary(h):
    (
        x,
        y,
        z,
        _yaw,
        pitch,
        n,
        total,
        err,
        ratio,
        spread,
        width,
        area,
        sim,
        rank,
        views,
        strength,
        light,
        corr,
        overlap,
        age,
        speed,
    ) = np.moveaxis(h[..., 3:], -1, 0)
    # Отсутствуют номера станций, направлений, пространственных компонент и кадров.
    return np.stack(
        [
            np.log1p(n),
            np.log1p(total),
            n / np.maximum(total, 1),
            err,
            ratio,
            np.log1p(100 * spread),
            np.log1p(width),
            np.sqrt(area),
            sim,
            np.log1p(rank),
            np.log1p(views),
            np.log1p(strength),
            np.log1p(np.hypot(x, y)),
            np.log1p(10 * np.abs(z)),
            np.abs(pitch),
            age,
            np.log1p(speed),
            h[..., 2],
            np.log1p(light),
            corr,
            overlap,
        ],
        -1,
    ).astype("f")


def pack(h, lengths):
    assert lengths.max() <= PAD
    a = np.zeros((len(lengths), PAD, h.shape[-1]), "f")
    mask = np.arange(PAD) < lengths[:, None]
    a[mask] = h
    return a, mask


def reset(name, n):
    z = np.arange(n) == 0
    if name.removesuffix("_12") in ("train", "dev", "test", "aug"):
        z[::80] = True
    return z


def build(name, adj=None):
    t = time.monotonic()
    path = ROOT / ("seq_" + name + ".npz")
    b = dict(np.load(path))
    h, _mask = pack(b["h"], b["lengths"])
    g = Geometry(graph() if adj is None else adj)
    current, linked = g.edges(h, h, np.ones(len(h)))
    prev = np.roll(h, 1, axis=0)
    past, temporal = g.edges(h, prev, b["dt"])
    linked &= ~np.eye(PAD, dtype=bool)
    temporal[reset(name, len(h))] = False
    ids = np.array([g.address(x[0], x[3:6]) for x in b["h"]], int)
    np.savez(
        ROOT / ("graph_" + name + ".npz"),
        current=current.astype("f2"),
        past=past.astype("f2"),
        linked=linked,
        temporal=temporal,
        address=ids,
    )
    print(name, len(h), time.monotonic() - t, flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        build(s)
