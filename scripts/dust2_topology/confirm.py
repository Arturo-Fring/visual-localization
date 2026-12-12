"""Запасная карта может восстановить локализацию после двух согласованных наблюдений."""

import json

import numpy as np
from accuracy import metrics
from frame import H
from localize import AtlasPlaces


def combine(model, base, extra, confirm=True):
    rows = []
    previous = None
    for i, (a, b) in enumerate(zip(base, extra, strict=True)):
        if i % 150 == 0:
            previous = None
        x = model.m.metric(b["center"])[:2] if b["n"] else None
        agree = (
            x is not None
            and previous is not None
            and np.linalg.norm(x - previous) <= 0.4
        )
        rows.append(a if a["n"] or (confirm and not agree) else b)
        previous = x
    return model.fuse(rows, "speed")


def score(folder):
    m = AtlasPlaces()
    b = np.load(H / "eval/physical.npz")
    q = np.load(H / "eval" / f"{folder}.npy").reshape(-1, 5)
    x = (q[:, :2] - b["translation"]) @ b["rot"].T / b["scale"]
    prefix = "" if folder == "passes" else folder + "_"
    base = json.loads((H / f"{prefix}pnp.json").read_text())
    assert len(base) == len(x)
    pred = {k: m.fuse(base, k) for k in ["speed", "hold", "graph"]}
    pred["pnp"] = np.array(
        [m.m.metric(v["center"])[:2] if v["n"] else [np.nan, np.nan] for v in base]
    )
    for key in ["directed", "random"]:
        extra = json.loads((H / f"{prefix}new_{key}.json").read_text())
        pred[key] = combine(m, base, extra)
        pred[key + "_unguarded"] = combine(m, base, extra, False)
        np.testing.assert_allclose(
            pred[key][:93], combine(m, base[:93], extra[:93]), equal_nan=True
        )
    results = {}
    for k, v in pred.items():
        r = metrics(m, x, v, b["scale"])
        target = m.snap.query(x)[0] * b["scale"] <= 0.25
        accept = np.isfinite(v).all(1) & (m.snap.query(np.nan_to_num(v))[0] <= 0.25)
        ok = m.place(x) == m.place(np.nan_to_num(v))
        r["support"] = [
            int(sel.sum())
            for sel in (target, accept, accept & target & ok, accept & ~target)
        ]
        results[k] = r
    print(H, folder, [(k, r["correct"], r["gross"]) for k, r in results.items()])
    return results


if __name__ == "__main__":
    out = {s: score(s) for s in ("passes", "offset", "reserve")}
    (H / "eval/confirm.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
