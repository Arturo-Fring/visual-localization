"""Потоковый расчёт по ранее записанным измерениям. Эталон не загружается."""

import sys
import time

import cv2
import numpy as np
from atlas_links import atlas
from decide import utility
from links import graph
from propose import image_file
from relations import reset
from transport import Surface, Transport
from visual import ROOT


def inputs(name):
    tag = name.removesuffix("_12")
    seq = dict(np.load(ROOT / f"seq_{name}.npz"))
    edges = dict(np.load(ROOT / f"optical_{tag}.npz"))
    assert len(edges["off"]) == len(seq["dt"]) + 1
    return seq, edges


def scenario(name):
    if name.startswith("room-"):
        from bridge import RoomMapper

        m = RoomMapper("court" if name == "room-court" else "rooms")
        return Surface(m.graph, m), m.graph
    return Surface(atlas("closure")), graph()


def run(name, env, data, model="time", variant="full", *, source=None, **opts):
    surface, base = env
    seq, edges = data
    prob = np.load(ROOT / f"scores_{name}_both.npz")[model].mean(0)
    scores = utility(prob)
    h = seq["h"]
    sizes = seq["lengths"]
    offsets = np.r_[0, np.cumsum(sizes)]
    start = reset(name, len(sizes))
    tracker = Transport(surface, base, **opts)
    result = np.zeros((len(sizes), h.shape[1]))
    reason = np.zeros(len(sizes), int)
    address = np.full(len(sizes), -1)
    winner = np.full(len(sizes), -1)
    stats = np.zeros((len(sizes), 8))
    ms = []

    def fetch(i):
        if source is not None:
            return source(i)
        return cv2.imread(str(image_file(name.removesuffix("_12"), i)), 0)

    for i, dt in enumerate(seq["dt"]):
        t = time.monotonic()
        if start[i]:
            tracker.reset()
        obs = edges["edges"][edges["off"][i] : edges["off"][i + 1]]
        row = tracker.step(
            h[offsets[i] : offsets[i + 1]],
            scores[i, : sizes[i]],
            dt,
            obs,
            fetch=fetch,
            frame=i,
        )
        if row is not None:
            result[i] = row
            address[i] = tracker.prev[0]
        reason[i] = tracker.reason
        stats[i] = tracker.stats
        winner[i] = tracker.index
        ms.append((time.monotonic() - t) * 1000)
    np.savez(
        ROOT / f"transport_{name}_{variant}.npz",
        h=result,
        reason=reason,
        address=address,
        winner=winner,
        stats=stats,
        ms=ms,
    )
    print(name, variant, np.bincount(reason), round(sum(ms) / 1000, 2), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for name in sys.argv[1:]:
        data = inputs(name)
        env = scenario(name)
        run(name, env, data, variant="fresh", mode="fresh")
