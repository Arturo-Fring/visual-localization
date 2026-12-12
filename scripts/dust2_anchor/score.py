"""Оценка после записи неизменяемых предсказаний. В локализатор не импортируется."""

import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(".lab/dust2/anchor")


def load(name):
    return json.loads((OUT / (name + ".json")).read_text())


def summarize(name):
    split = name.split("_", 2)[-1]
    truth = load(split.removesuffix("_stress") + "_truth")
    pred = load(name)
    assert len(pred) == len(truth)
    gt = np.array([p["node"] for p in truth])
    nodes = np.array([p["node"] for p in pred])
    ok = nodes == gt
    answered = nodes >= 0
    d = np.array(
        [
            np.linalg.norm(np.subtract(p["center"][:2], t["center"][:2]))
            if "center" in p
            else np.inf
            for t, p in zip(truth, pred)
        ]
    )
    n = np.array([p["n"] for p in pred])

    def retrieval(method, k):
        return sum(t["node"] in p[method][:k] for t, p in zip(truth, pred))

    def median(a):
        return float(np.median(a)) if len(a) else None

    s = {
        "count": len(pred),
        "places": len(set(gt)),
        "eigen1": retrieval("eigen", 1),
        "eigen3": retrieval("eigen", 3),
        "vote1": retrieval("vote", 1),
        "vote3": retrieval("vote", 3),
        "correct": int(ok.sum()),
        "answered": int(answered.sum()),
        "gross": int(((d > 2) & answered).sum()),
        "within25cm": int((d < 0.25).sum()),
        "medianXY": median(d[answered]),
        "p95XY": float(np.quantile(d[answered], 0.95)) if any(answered) else None,
        "macro": float(np.mean([ok[gt == u].mean() for u in set(gt)])),
        "medianN": median(n),
        "ms": median([p["ms"] for p in pred]),
    }
    s["by_place"] = {
        int(u): [int(ok[gt == u].sum()), int((gt == u).sum())] for u in set(gt)
    }
    s["errors"] = [
        [
            int(i),
            int(gt[i]),
            int(nodes[i]),
            round(d[i], 4) if answered[i] else None,
            int(n[i]),
        ]
        for i in np.flatnonzero(~ok)
    ]
    print(
        name,
        " ".join(
            f"{k}={round(v, 4) if isinstance(v, float) else v}"
            for k, v in s.items()
            if k not in ("errors", "by_place")
        ),
    )
    print(s["errors"][:8])
    return s


if __name__ == "__main__":
    for name in sys.argv[1:]:
        s = summarize(name)
        (OUT / (name + "_metrics.json")).write_text(json.dumps(s, indent=1))
