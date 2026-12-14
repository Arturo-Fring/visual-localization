"""Проверка вклада согласования по кадрам и по адресам."""

import sys

import numpy as np
from assess_relay import Audit
from consensus import inference
from visual import ROOT


def evaluate(name):
    data = np.load(ROOT / f"seq_{name}.npz")
    h = data["h"]
    off = np.r_[0, np.cumsum(data["lengths"])[:-1]]
    idx, value, c, addr, n = inference(name)
    good = (idx >= 0) & (value >= 0)
    ids = (off + idx)[good]
    q = h[ids].copy()
    old = Audit(name, q, good.astype(int))
    q[:, 3:6] = c[good]
    new = Audit(name, q, good.astype(int))
    print(name, (addr == old.label[:, None]).sum(0), np.median(n), flush=True)
    for a in [old, new]:
        print(
            (a.err <= 0.5).sum(),
            (a.err > 2).sum(),
            np.percentile(a.err, [50, 90, 99]).round(4),
            a.y.sum(),
            flush=True,
        )


if __name__ == "__main__":
    for s in sys.argv[1:]:
        evaluate(s)
