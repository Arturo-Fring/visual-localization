"""Ошибки поддержанных оптическим потоком решений. Только после инференса."""

import sys

import numpy as np
from assess_relay import Audit
from visual import ROOT


def measure(name, variant):
    d = dict(np.load(ROOT / f"transport_{name}_{variant}.npz"))
    take = d["address"] >= 0
    a = Audit(name, d["h"][take], take.astype(int))
    err = np.full(len(take), np.inf)
    err[take] = a.err
    exact = take & (d["address"] == a.label)
    reward = np.zeros(len(take), int)
    reward[take] = a.y
    return {
        "correct": err <= 0.5,
        "gross": take & (err > 2),
        "address": exact,
        "reward": reward,
        "accepted": take,
        "err": err,
        "reason": d["reason"],
        "stats": d["stats"],
    }


def show(name, variant):
    a = measure(name, variant)
    print(
        name,
        variant,
        "good,exact,gross,refused,utility",
        *[a[k].sum() for k in ("correct", "address", "gross")],
        (~a["accepted"]).sum(),
        a["reward"].sum(),
    )
    for k in (1, 2, 3):
        m = a["reason"] == k
        print(
            k,
            m.sum(),
            a["correct"][m].sum(),
            a["gross"][m].sum(),
            np.where(m & (a["err"] > 0.5))[0][:25],
        )


if __name__ == "__main__":
    for s in sys.argv[1:]:
        show(s, "full")
