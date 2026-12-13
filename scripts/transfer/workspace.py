"""Подключение одной сборки к существующим модулям, по одной карте на процесс."""

import os
from pathlib import Path

import numpy as np

ROOT = Path(".lab/transfer")
KNOWN = ("office", "apartment_0")


def bind(version, site):
    source = ROOT / "atlas" / site
    root = ROOT / version
    dest = root / "atlas" / site
    topo = root / "topology" / site
    extra = root / "field" / site
    for p in (dest, topo, extra):
        p.mkdir(exist_ok=True, parents=True)
    for name in ("rgb", "keys", "depth", "K.npy", "appearance.npz"):
        f = dest / name
        if not f.is_symlink():
            f.symlink_to(os.path.relpath(source / name, dest))
    os.environ["MOTION_ROOT"] = str(dest)
    import frame

    frame.H = topo
    import field_data

    field_data.P = extra
    field_data.METHODS = ("rotate", "turn_cover", "turn_random")
    field_data.DIVISORS = (1,)
    return dest, topo, extra


def stats(path):
    data = np.load(path / "clean/sparse.npz")
    return len(data["ids"]), int(data["valid"].sum()), len(data["d"])


SITES = (*KNOWN, "apartment_1")
MODES = ("rotate", "turn_cover", "turn_random")


def sites(split):
    if split == "frontier":
        return ("office",)
    if split == "stress":
        return (*KNOWN, "apartment_2")
    if split not in ("dev", "test"):
        raise ValueError(split)
    return SITES


def clips(split):
    if split == "frontier":
        return [[("office", 120 * j + i) for i in range(120)] for j in range(10)]
    items = []
    for run in range(10):
        group = sites(split) if run < 5 else KNOWN
        cut = (43, 81, 39, 88, 60)[run] if run < 5 else 120
        for j, site in enumerate(group):
            items.append(
                [
                    (site if t < cut else group[(j + 1) % len(group)], 120 * run + t)
                    for t in range(120)
                ]
            )
    assert len({k for clip in items for k in clip}) == 3000
    return items
