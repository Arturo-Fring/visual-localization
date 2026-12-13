"""Проверка регулярного сбора без известного шага и привязки начала прохода."""

import sys

import solve
from room_data import ROOT, link


def run(mode, site):
    src = ROOT / mode / "atlas" / site
    folder = src / "metric"
    dest = ROOT / (mode + "_regular") / "atlas" / site
    out = dest / "metric"
    out.mkdir(exist_ok=True, parents=True)
    for k in ("depth", "rgb", "K.npy", "keys", "loops", "appearance.npz"):
        link(dest / k, src / k)
    for f in ("measured.npz", "backproject.npz", "verify.npz", "seed.npz"):
        link(out / f, folder / f)
    solve.run(mode + "_regular", site, True)


if __name__ == "__main__":
    run(*sys.argv[1:])
