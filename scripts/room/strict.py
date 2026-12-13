"""Строгая симметричная проверка Transfer. Пропущенная глубина снижает поддержку."""

import sys

import numpy as np
from room_data import ROOT, link


def run(mode, site):
    src = ROOT / mode / "atlas" / site
    folder = src / "metric"
    dest = ROOT / (mode + "_strict") / "atlas" / site
    out = dest / "metric"
    out.mkdir(exist_ok=True, parents=True)
    for k in ("depth", "rgb", "K.npy", "keys", "loops", "appearance.npz"):
        link(dest / k, src / k)
    for f in ("measured.npz", "backproject.npz"):
        link(out / f, folder / f)
    import os

    os.environ["MOTION_ROOT"] = str(src)
    import verify_edges as ve

    ve.ROOT = ROOT / (mode + "_strict")
    ve.run(site)
    stats = np.load(out / "verify.npz")["stats"]
    walls = np.load(ROOT / (mode + "_planes") / "atlas" / site / "metric/verify.npz")[
        "walls"
    ]
    np.savez(out / "verify.npz", walls=walls, stats=stats)


if __name__ == "__main__":
    run(*sys.argv[1:])
