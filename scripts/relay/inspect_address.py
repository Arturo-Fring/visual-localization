"""Ошибка метрической позы и ошибка адреса при неизменной выдаче разделены."""

import sys

import numpy as np
from assess_relay import Audit
from atlas_links import atlas
from visual import ROOT, rotation


def run(names):
    for mode in (
        "base",
        "photo",
        "photo_cycle",
        "photo_strict",
        "dual",
        "either",
        "wide",
        "all",
        "closure",
    ):
        g = atlas(mode)
        ref = np.load(ROOT / "eval/world.npz")["poses"][::6]
        err = [
            np.linalg.norm(ref[u, :3] + rotation(ref[u, 3]) @ p.t - ref[v, :3])
            for u, row in enumerate(g)
            for v, p in row.items()
            if u < v
        ]
        print(
            mode,
            len(err),
            sum(np.array(err) > 0.5),
            sum(len(row) == 1 for row in g),
            end=" ",
        )
        for name in names:
            d = np.load(ROOT / f"consensus_{name}.npz")
            ok = d["idx"] >= 0
            a = Audit(name, d["h"][ok], ok.astype(int))
            h = d["h"][ok]
            addr = []
            for x in h:
                adj = g[int(x[0])]
                addr.append(
                    list(adj)[
                        np.argmin(
                            np.linalg.norm(
                                np.array([p.t for p in adj.values()]) - x[3:6], axis=1
                            )
                        )
                    ]
                )
            print(name, int((np.array(addr) == a.label[ok]).sum()), end=" ")
        print()


if __name__ == "__main__":
    run(sys.argv[1:])
