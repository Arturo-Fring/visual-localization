"""Закрытая оценка масштаба, положения и глубины. Никаких записей в банки измерений."""

import json
import sys

import numpy as np
from room_data import ROOT, source


def quant(x):
    return np.percentile(x, [50, 90, 99, 100]).tolist()


def fit(x, y):
    a = x - x.mean(0)
    b = y - y.mean(0)
    u, _, v = np.linalg.svd(a.T @ b)
    u[:, -1] *= np.sign(np.linalg.det(u @ v))
    r = u @ v
    t = y.mean(0) - x.mean(0) @ r
    scale = (a @ r * b).sum() / (b * b).sum()
    return r, t, scale


def trajectory(x, y):
    r, t, s = fit(x, y)
    err = np.linalg.norm(x @ r + t - y, axis=1)
    jump = np.linalg.norm(np.diff(x, axis=0) @ r - np.diff(y, axis=0), axis=1)
    return {
        "count": len(y),
        "ate": quant(err),
        "over25": int((err > 0.25).sum()),
        "scale": float(s),
        "step": quant(jump),
        "rmse": float(np.sqrt(np.mean(err**2))),
    }


def evaluate(mode, site):
    src = source(site)
    p = ROOT / mode / "atlas" / site
    gt = np.load(src / "eval/survey.npy")
    tables = {}
    for i in range(0, len(gt), 4):
        a, b = [
            np.load(d / "depth" / f"{i:05}.npy")[::4, ::4] * 0.001 for d in (src, p)
        ]
        for lo, hi in [(0.25, 2), (2, 5), (5, 12), (0.25, 12)]:
            v = (a >= lo) & (a < hi)
            tables.setdefault(str(lo) + "-" + str(hi), []).append(
                np.stack([a[v], b[v]], axis=1)
            )
    result = {"depth": {}}
    for key, vals in tables.items():
        a, b = np.vstack(vals).T
        use = b > 0
        e = np.abs(a[use] - b[use])
        result["depth"][key] = {
            "n": len(a),
            "coverage": float(use.mean()),
            "median_ratio": float(np.median(b[use] / a[use])),
            "abs": quant(e),
            "good5cm": float((e < 0.05).sum() / len(a)),
            "abs_rel": float((e / a[use]).mean()),
        }
    path = p / "metric"
    if (path / "sync.npz").exists():
        for k, v in dict(np.load(path / "sync.npz")).items():
            result[k] = trajectory(v[:, :2], gt[:, :2])
        result["pitch"] = quant(
            np.abs(np.degrees(np.load(path / "backproject.npz")["pitch"] - gt[:, 4]))
        )
    out = ROOT / "eval" / mode
    out.mkdir(exist_ok=True, parents=True)
    (out / (site + ".json")).write_text(
        json.dumps(result, indent=1, allow_nan=False) + "\n"
    )
    d = result["depth"]["0.25-12"]
    print(
        mode,
        site,
        "valid,ratio,med,hit5",
        np.round([d["coverage"], d["median_ratio"], d["abs"][0], d["good5cm"]], 4),
        "ate",
        np.round(result.get("step1", {}).get("ate", []), 3),
        flush=True,
    )


if __name__ == "__main__":
    for s in sys.argv[2:]:
        evaluate(sys.argv[1], s)
