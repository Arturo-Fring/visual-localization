"""Чувствительность к допустимому времени разрыва на разработке."""

import sys

import numpy as np
from continuity import choose
from links import graph
from metrics import Audit, score
from visual import ROOT


def sweep(name):
    seq = np.load(ROOT / ("seq_" + name + ".npz"))
    addr = np.load(ROOT / ("graph_" + name + ".npz"))["address"]
    audit = Audit(name, seq["h"], seq["lengths"])
    g = graph()
    for seconds in (0, 0.375, 0.5, 0.75, 1, 1.5, 2):
        idx, _ = choose(name, seconds, g=g)
        row, _ = score(audit, addr, idx, np.ones(len(idx)))
        print(
            name,
            seconds,
            *[row[k] for k in ("correct", "place", "reject", "gross", "utility")],
            flush=True,
        )


if __name__ == "__main__":
    for s in sys.argv[1:]:
        sweep(s)
