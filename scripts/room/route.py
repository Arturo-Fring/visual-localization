"""Путь между физическими местами. Проходимость обязательна на каждом шаге."""

import itertools
import sys
from pathlib import Path

import numpy as np
from floorplan import STEP, load
from places import graph, road
from room_data import bundle


def route(mode, site, start=None, end=None, patch=None):
    a = load(mode, site, patch)
    g = (
        graph(mode, site, patch)
        if patch
        else dict(np.load(bundle(mode, site) / "places.npz"))
    )
    if start is None:
        start, end = g["names"][[0, -1]]
    if end is None or min(start, end) < 0 or max(start, end) >= len(g["centers"]):
        raise ValueError("Неверные номера мест")
    grid = road(a["allowed"])
    u, v = grid.index[tuple(g["centers"][[start, end]].T)]
    path = grid.path(u, v)
    codes = g["labels"][tuple(path.T)]
    ids = codes[np.r_[True, np.diff(codes) != 0]]
    assert (codes >= 0).all() and (np.abs(np.diff(path, axis=0)).sum(1) == 1).all()
    pairs = set(map(tuple, g["edges"]))
    assert all(tuple(sorted(e)) in pairs for e in itertools.pairwise(ids))
    print(" → ".join(map(str, ids)), round((len(path) - 1) * STEP, 2), "м")
    return path


if __name__ == "__main__":
    args = sys.argv[3:]
    if len(args) not in (0, 2, 3):
        raise SystemExit("Ожидаются два номера мест и необязательный JSON")
    route(
        *sys.argv[1:3],
        *map(int, args[:2]),
        patch=Path(args[2]) if len(args) == 3 else None,
    )
