"""Оценка в системе симулятора только для уже сохранённых карт и прогнозов."""

import json
import sys

import numpy as np
from common import D, apply, sim3

A = D.parent / "anchor"
m = json.loads((A / "map.json").read_text())
vertices = np.array(m["xyz"])
labels = np.array(m["labels"])


def truth(tag):
    return np.load(D / "eval" / ("control.npy" if tag == "control" else "poses.npy"))


def rotation(p):
    yaw, pitch = p[:, 3:].T
    c, s = np.cos(yaw), np.sin(yaw)
    a, b = np.cos(pitch), np.sin(pitch)
    return np.stack(
        [np.c_[s, -c, s * 0], np.c_[-c * b, -s * b, -a], np.c_[a * c, a * s, -b]],
        axis=-1,
    )


def angular(r, t):
    return np.rad2deg(np.arccos(np.clip(((r * t).sum((1, 2)) - 1) / 2, -1, 1)))


def node(xy):
    return labels[
        np.linalg.norm(xy[:, None, :2] - vertices[None, :, :2], axis=2).argmin(1)
    ]


def align(tag, metric=False):
    data = np.load(D / tag / "sparse.npz")
    gt = truth(tag)[data["ids"]]
    T = data["T"]
    ok = data["valid"]
    tr = sim3(T[ok, :, 3], gt[ok, :3], metric)
    predicted = apply(T[:, :, 3], tr)
    err = np.linalg.norm(predicted - gt[:, :3], axis=1)
    ang = angular(tr[1].T @ T[:, :, :3], rotation(gt))
    result = {
        "total": len(T),
        "valid": int(ok.sum()),
        "scale": tr[0],
        "ate": np.sqrt(np.mean(err[ok] ** 2)),
        "angles": np.percentile(ang[ok], [50, 95]).tolist(),
        "dist": np.percentile(err[ok], [50, 95, 100]).tolist(),
        "gross": int((err[ok] > 1).sum()),
    }
    return tr, result


def inputs(split):
    if split.startswith("fresh"):
        pos = np.load(D / "eval/fresh.npy")[:, :3]
        return pos, node(pos), np.arange(len(pos))
    part = split.removesuffix("_stress")
    q = json.loads((A / f"{part}_truth.json").read_text())
    sel = np.load(D / f"{part}_ids.npy")
    return np.array([a["center"] for a in q]), np.array([a["node"] for a in q]), sel


def measure(tag, mode, split, tr):
    gt, y, sel = inputs(split)
    ref = tag == "anchor"
    path = A / f"final_full_{split}.json" if ref else D / tag / f"{mode}_{split}.json"
    if ref and split.startswith("fresh"):
        path = D / f"anchor_{split}.json"
    rows = json.loads(path.read_text())
    assert len(rows) == len(gt)
    pred = np.array([p.get("center", [0.0, 0.0, 0.0]) for p in rows])
    if not ref:
        pred = apply(pred, tr)
    valid = np.array([p["n"] > 0 for p in rows])
    out = node(pred)
    out[~valid] = -1
    if ref:
        assert np.array_equal(out, [a["node"] for a in rows])
    err = np.linalg.norm(pred[:, :2] - gt[:, :2], axis=1)
    ok = out == y
    dist = err[sel][valid[sel]]
    s = {
        "n": len(sel),
        "accepted": int(valid[sel].sum()),
        "correct": int(ok[sel].sum()),
        "within25": int((dist < 0.25).sum()),
        "gross": int((dist > 2).sum()),
        "med": float(np.median(dist)) if len(dist) else None,
        "p95": float(np.percentile(dist, 95)) if len(dist) else None,
    }
    if not ref:
        np.savez(
            D / "eval" / f"{tag}_{mode}_{split}.npz",
            sel=sel,
            pred=pred,
            gt=gt,
            y=y,
            out=out,
            valid=valid,
            err=err,
        )
    return s


if __name__ == "__main__":
    for tag in sys.argv[1].split(","):
        tr, res = (
            (None, {})
            if tag == "anchor"
            else align(tag, tag in ("wheel", "depth", "prior", "direct"))
        )
        print(tag, res)
        (D / "eval" / f"{tag}_pose.json").write_text(json.dumps(res))
        for mode in sys.argv[2].split(","):
            for split in sys.argv[3:]:
                s = measure(tag, mode, split, tr)
                (D / "eval" / f"{tag}_{mode}_{split}.json").write_text(json.dumps(s))
                print(tag, mode, split, s)
