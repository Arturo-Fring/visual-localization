"""Декодирование на графе, затем независимый аудит. Время в секундах."""

import json
import sys

import numpy as np
from consensus import nearest, refine
from continuity import follow
from decide import pick, utility
from links import graph
from metrics import Audit, score
from relations import pack, reset
from visual import ROOT


def infer(name, temporal=True, g=None):
    raw = np.load(ROOT / ("seq_" + name + ".npz"))
    dt = raw["dt"]
    h, valid = pack(raw["h"], raw["lengths"])
    g = graph() if g is None else g
    s = utility(np.load(ROOT / f"scores_{name}_both.npz")["time"].mean(0))
    idx, v = pick(s, valid)
    idx[v < 0] = -1
    support = np.zeros(len(v))
    if temporal:
        idx, support = follow(h, valid, s, dt, reset(name, len(h)), g)
    votes = np.zeros(len(idx), int)
    address = np.full(len(idx), -1)
    result = np.zeros((len(idx), len(h[0, 0])))
    for i, j in enumerate(idx):
        if j < 0:
            continue
        row = h[i, j].copy()
        row[3:6], votes[i] = refine(g, h[i, valid[i]], s[i, valid[i]], j)
        address[i] = nearest(g, int(row[0]), row[3:6])
        result[i] = row
    return {
        "idx": idx,
        "h": result,
        "votes": votes,
        "address": address,
        "support": support,
        "dt": dt,
    }


def evaluate(name, temporal=True):
    out = infer(name, temporal)
    title = "path" if temporal else "consensus"
    np.savez(ROOT / f"{title}_{name}.npz", **out)
    take = out["idx"] >= 0
    a = Audit(name, out["h"][take], take.astype(int))
    basic, data = score(
        a, out["address"][take], np.where(take, 0, -1), np.ones(len(take))
    )
    basic = {
        k: v
        for k, v in basic.items()
        if not k.startswith("bad") and not k.startswith("gross") or k == "gross"
    }
    basic["q"] = (
        np.percentile(a.err, [50, 90, 99]).round(5).tolist() if take.any() else []
    )
    print(name, title, basic, flush=True)
    (ROOT / f"eval/{title}_{name}.json").write_text(json.dumps(basic, indent=2))
    return data


if __name__ == "__main__":
    for s in sys.argv[1:]:
        for use in (False, True):
            evaluate(s, use)
