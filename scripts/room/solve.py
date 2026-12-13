"""Доводка поз одним и тем же графом GTSAM после новой инициализации."""

import sys

import numpy as np
from room_data import ROOT


def run(mode, site, regular=False):
    import workspace

    workspace.ROOT = ROOT / mode
    import sync

    p = workspace.ROOT / "atlas" / site / "metric"

    def init(raw, stats, walls):
        poses = np.load(p / "seed.npz")["poses"]
        u, v = raw[:, :2].T.astype(int)
        xy = poses[:, 0] + 1j * poses[:, 1]
        delta = raw[:, 2] + 1j * raw[:, 3]
        err = abs((xy[v] - xy[u]) * np.exp(-1j * poses[u, 2]) - delta)
        step = np.median(abs(delta[v == u + 1]))
        ok = (v == u + 1) & (v != len(xy) // 2) & (err < step / 2)
        return xy, poses[:, 2], np.isin(np.arange(len(xy) - 1), u[ok])

    sync.integrate = init
    sync.solve(site, True, regular=regular)
    with np.load(p / "stable.npz") as res:
        np.savez(p / "sync.npz", **dict(res))


if __name__ == "__main__":
    run(*sys.argv[1:])
