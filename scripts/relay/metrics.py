"""Подсчёт после вывода. Адрес декодирован по восстановленным связям до оценки."""

import json
import sys

import numpy as np
from assess_relay import Audit
from decide import methods
from visual import ROOT


def score(audit, address, idx, value):
    ids = np.r_[0, np.cumsum(audit.lengths)[:-1]] + idx
    emitted = (idx >= 0) & (value >= 0)
    off = np.zeros(len(ids), bool)
    if audit.q is None:
        off[:] = True
    err = np.full(len(ids), np.inf)
    err[idx >= 0] = audit.err[ids[idx >= 0]]
    exact = np.zeros(len(ids), bool)
    exact[idx >= 0] = address[ids[idx >= 0]] == audit.label[idx >= 0]
    ok = (err <= 0.5) & emitted
    gross = (err > 2) & emitted
    reward = ok.astype(int) - (emitted & ~ok) - 9 * gross
    order = np.argsort(-value, kind="stable")
    result = {
        "correct": ok.sum(),
        "place": (emitted & exact).sum(),
        "reject": (~emitted).sum(),
        "gross": gross.sum(),
        "utility": reward.sum(),
        "eligible": (idx >= 0).sum(),
        "first": ok[::80].sum(),
        "wrong": (emitted & ~ok).sum(),
    }
    for percent in (80, 90, 95, 98, 99):
        n = round(len(ids) * percent / 100)
        if (idx >= 0).sum() >= n:
            result[f"bad{percent}"] = (err[order[:n]] > 0.5).sum()
            result[f"gross{percent}"] = (err[order[:n]] > 2).sum()
    return {k: int(v) for k, v in result.items()}, {
        "err": err,
        "exact": exact,
        "accepted": emitted,
        "reward": reward,
        "correct": ok,
        "ids": ids,
    }


def evaluate(name, prefix="both", verbose=True):
    seq = np.load(ROOT / ("seq_" + name + ".npz"))
    addr = np.load(ROOT / ("graph_" + name + ".npz"))["address"]
    audit = Audit(name, seq["h"], seq["lengths"])
    out = {}
    details = {}
    if verbose:
        print(name, prefix, "correct place reject gross utility wrong@90 wrong@98")
    for title, (idx, value) in methods(name, prefix).items():
        row, extra = score(audit, addr, idx, value)
        if verbose:
            print(
                title,
                *[
                    row.get(k, "-")
                    for k in (
                        "correct",
                        "place",
                        "reject",
                        "gross",
                        "utility",
                        "bad90",
                        "bad98",
                    )
                ],
            )
        out[title] = row
        details[title] = extra
    (ROOT / "eval" / f"{name}_{prefix}.json").write_text(json.dumps(out, indent=2))
    return out, details


if __name__ == "__main__":
    for name in sys.argv[2:]:
        evaluate(name, sys.argv[1])
