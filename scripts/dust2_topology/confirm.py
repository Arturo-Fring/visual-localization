"""Запасная карта может восстановить локализацию после двух согласованных наблюдений."""

import json

import numpy as np
from accuracy import metrics, support
from frame import H
from localize import AtlasPlaces
from tracker import replay


def combine(model, base, extra, confirm=True, cold=False):
    mode = "cold" if cold else "confirmed" if confirm else "unguarded"
    return replay(model, base, mode, extra)


def score(folder):
    m = AtlasPlaces()
    b = np.load(H / "eval/physical.npz")
    q = np.load(H / "eval" / f"{folder}.npy").reshape(-1, 5)
    x = (q[:, :2] - b["translation"]) @ b["rot"].T / b["scale"]
    prefix = "" if folder == "passes" else folder + "_"
    base = json.loads((H / f"{prefix}pnp.json").read_text())
    assert len(base) == len(x)
    pred = {k: m.fuse(base, k) for k in ["speed", "hold", "graph"]}
    pred["pnp"] = m.fuse(base, "single")
    for key in ["directed", "random"]:
        extra = json.loads((H / f"{prefix}new_{key}.json").read_text())
        pred[key] = combine(m, base, extra)
        if key == "directed":
            pred["cold"] = combine(m, base, extra, cold=True)
        pred[key + "_unguarded"] = combine(m, base, extra, False)
        np.testing.assert_allclose(
            pred[key][:93], combine(m, base[:93], extra[:93]), equal_nan=True
        )
    results = {}
    for k, v in pred.items():
        r = metrics(m, x, v, b["scale"])
        r["support"], _ = support(m, x, v, b["scale"])
        results[k] = r
    print(H, folder, [(k, r["correct"], r["gross"]) for k, r in results.items()])
    return results


if __name__ == "__main__":
    out = {s: score(s) for s in ("passes", "offset", "reserve")}
    (H / "eval/confirm.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
