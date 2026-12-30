"""Одинаковая оптимизация пилотного графа и уточнённых связей."""

import sys

from base import np, out, read
from graph import optimize
from windows import root, sites


def run(site, mode):
    p = out / site
    d = root / site
    keys = read(p / "keys.json")
    g = dict(np.load(p / "graph.npz"))
    icp = dict(np.load(d / "icp.npz"))
    ids = icp["idx"]
    T = icp["T"]
    pairs = g["pairs"][ids]
    kinds = g["kinds"][ids]
    assert np.array_equal(ids, np.flatnonzero(g["mask"]))
    w = np.sqrt(np.clip(np.diff(np.load(p / "accepted.npz")["off"]) / 30, 0.25, 4))
    w = np.pad(w, (0, len(g["T"]) - len(w)), constant_values=0.55)
    if mode == "pilot":
        optimize(site, keys, g["pairs"], g["T"], g["kinds"], w, d / "pilot.npz")
        with np.load(d / "pilot.npz") as replay:
            assert np.array_equal(replay["mask"], g["mask"])
            assert np.allclose(replay["X"], g["X"], atol=1e-7)
        return
    w = w[ids]
    if mode == "prune":
        T = g["T"][ids]
    if mode == "aug":
        extra = read(d / "extra.json")
        for row in extra:
            if not row["ok"]:
                continue
            pairs = np.vstack((pairs, [row["i"], row["j"]]))
            T = np.concatenate((T, [row["T"]]))
            w = np.append(w, row["weight"])
            kinds = np.append(kinds, row["kind"])
    optimize(site, keys, pairs, T, kinds, w, d / f"{mode}.npz")


if sys.argv[1] not in ("pilot", "prune", "dense", "aug"):
    raise SystemExit("Ожидается pilot, prune, dense или aug")
for site in sites:
    run(site, sys.argv[1])
