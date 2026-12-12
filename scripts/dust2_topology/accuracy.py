"""Оценка на размеченных проходах. Не передаёт позы локализатору."""

import json
import sys

import numpy as np
from frame import D, H
from localize import AtlasPlaces
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from tracker import PASS_LENGTH


def truth(offset=False):
    a = np.load(H / "eval/physical.npz")
    q = np.load(H / "eval" / ("offset.npy" if offset else "passes.npy")).reshape(-1, 5)
    return (q[:, :2] - a["translation"]) @ a["rot"].T / a["scale"], a["scale"]


def support(model, target, xy, scale):
    """Только оценщик переводит ОБА расстояния в физические метры."""
    valid = np.isfinite(xy).all(1)
    estimate = np.where(valid[:, None], xy, 0.0)
    inside = model.snap.query(target)[0] * scale <= 0.25
    accepted = valid & (model.snap.query(estimate)[0] * scale <= 0.25)
    correct = valid & (model.place(target) == model.place(estimate))
    counts = [
        int(sel.sum())
        for sel in (inside, accepted, accepted & inside & correct, accepted & ~inside)
    ]
    return counts, [int((correct & ~inside).sum()), int((~inside).sum())]


def metrics(model, target, xy, scale, pred=None):
    if target.shape != xy.shape or len(xy) % PASS_LENGTH or not len(xy):
        raise ValueError(
            "Разметка и прогноз должны содержать одинаковые полные проходы"
        )
    valid = np.isfinite(xy).all(1)
    d = np.linalg.norm(xy - target, axis=1) * scale
    label = model.place(np.nan_to_num(xy)) if pred is None else pred
    ok = (model.place(target) == label) & valid
    gross = valid & (d > 2)
    return {
        "correct": int(ok.sum()),
        "accepted": int(valid.sum()),
        "gross": int(gross.sum()),
        "near": int(sum(d < 0.25)),
        "median": float(np.median(d[valid])) if valid.any() else None,
        "pass": ok.reshape(-1, PASS_LENGTH).sum(1).tolist(),
        "far_pass": gross.reshape(-1, PASS_LENGTH).sum(1).tolist(),
    }


def run(offset=False):
    prefix = "offset_" if offset else ""
    model = AtlasPlaces()
    target, s = truth(offset)
    preds = dict(np.load(H / (prefix + "pred.npz")))
    result = {k: metrics(model, target, xy, s) for k, xy in preds.items()}
    y = model.place(target)
    ref = np.load(D / "eval/plan.npz")["poses"]
    q = np.load(H / "eval" / ("offset.npy" if offset else "passes.npy")).reshape(-1, 5)
    far = cKDTree(ref[:, :2]).query(q[:, :2])[0] >= 0.38
    for tag, v in preds.items():
        right = np.isfinite(v).all(1) & (model.place(np.nan_to_num(v)) == y)
        result[tag]["offset_correct"] = int(sum(right & far))
        result[tag]["offset_n"] = int(sum(far))
    posterior = np.load(H / (prefix + "posterior.npz"))
    for tag in posterior.files:
        p = posterior[tag]
        pred = p.argmax(1)
        valid = pred == y
        result[tag]["mass"] = int(valid.sum())
        result[tag]["entropy"] = float(-np.mean(np.sum(p * np.log(p + 1e-12), axis=1)))
        result[tag]["brier"] = float(
            np.mean(np.sum(p * p, axis=1) - 2 * p[np.arange(len(y)), y] + 1)
        )
    out = model.snap.query(target)[0] * s
    detail = {
        "outside_25cm": int(sum(out > 0.25)),
        "p95_snap": float(np.percentile(out, 95)),
    }
    # Контрольные сети имеют разную форму. Одна и та же оценённая поза для каждого разбиения.
    for mode in ["labels", "geo", "euclid", "parents"]:
        labels = model.z[mode][model.mask]
        actual = labels[model.snap.query(target)[1]]
        counts = np.bincount(actual)
        scores = {}
        for tag in ["salad", "pnp", "graph", "geo_0.6_0.03", "add_directed_1"]:
            pos = preds[tag]
            estimated = labels[model.snap.query(np.nan_to_num(pos))[1]]
            scores[tag] = int(sum((actual == estimated) & np.isfinite(pos).all(1)))
        detail[mode] = {
            "occupancy": int(sum(counts > 0)),
            "switches": int(
                np.count_nonzero(np.diff(actual.reshape(-1, PASS_LENGTH), axis=1))
            ),
            "chance": float(sum((counts / len(y)) ** 2)),
            "counts": scores,
        }
    # Связь между неоднозначностью дескрипторов и геометрией, без соседних кадров записи.
    ref = np.load(H / "ref_salad.npy")
    sim = ref @ ref.T
    ix = model.m.ids[model.m.anchor]
    sim[abs(ix[:, None] - ix) <= 80] = -2
    same = model.part[:, None] == model.part
    margin = np.where(same, sim, -2).max(1) - np.where(~same, sim, -2).max(1)
    bank = np.load(H / "shots.npz")
    quality = bank["quality"]
    usable = margin > -1
    radius = model.z["radius"][model.mask][model.snap.query(model.xy)[1]]
    corr = {}
    for title, v in [("clearance", radius), ("spread", quality)]:
        corr[title] = float(spearmanr(margin[usable], v[usable]).statistic)
    g = json.loads((H / "graph.json").read_text())
    groups = {}
    for kind in sorted({node["type"] for node in g["nodes"]}):
        sel = np.isin(y, [node["i"] for node in g["nodes"] if node["type"] == kind])
        correct = model.place(preds["salad"]) == y
        groups[kind] = [int(sum(correct & sel)), int(sum(sel))]
    detail.update(correlation=corr, margin_n=int(usable.sum()), by_type=groups)
    for k, v in result.items():
        print(
            k,
            v["correct"],
            v["gross"],
            round(v["median"], 3) if v["median"] is not None else "отказ",
            v.get("mass", ""),
            v["pass"][:4],
        )
    print(detail)
    (H / "eval" / (prefix + "visual.json")).write_text(
        json.dumps({"result": result, "detail": detail}, indent=2, allow_nan=False)
        + "\n"
    )
    np.savez(
        H / "eval" / (prefix + "frame_scores.npz"),
        target=target,
        y=y,
        margin=margin,
        usable=usable,
    )


if __name__ == "__main__":
    run("--offset" in sys.argv)
