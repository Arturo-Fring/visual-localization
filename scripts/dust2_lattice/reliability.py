"""Оценка риска принятия победителя. Обучение использует только прошлые серии."""

import sys
import time
from pathlib import Path

import numpy as np

Z = Path(".lab/dust2/lattice")
VARIANTS = {
    "single": ("flat", "none"),
    "sequential": ("flat", "hard"),
    "one": ("one", "hard"),
    "current": ("flow", "none"),
    "hard": ("flow", "hard"),
    "soft": ("flow", "soft"),
}


def diagnostics(x, m, w, j, history, kind):
    # Никаких координат или идентификаторов на входе модели. Только относительные признаки.
    h = m[j]
    same = m[:, 1] == h[1]
    addr = same & (m[:, 4] == h[4])
    support = (w > 0) & addr
    direct = m[:, 6] == 0
    base = x[j, :22].tolist()
    base.extend(
        [
            w[j],
            w[addr].sum(),
            w[~same].sum(),
            w[same & ~addr].sum(),
            1 - w.sum(),
            support.sum(),
            (support & direct).sum(),
            w[addr & direct].sum(),
            w[addr & ~direct].sum(),
        ]
    )
    if kind == "none":
        return base
    for lag in range(3):
        if lag >= len(history):
            base.extend([0.0, 0.0, 0.0])
            continue
        old, prob, best, elapsed = history[lag]
        if kind == "hard":
            old = old[[best]]
            prob = np.array([prob.sum()])
        match = old[:, 1] == h[1]
        delta = old[:, 2:4] - h[2:4]
        compat = np.exp(-0.5 * np.square(delta).sum(1) / (0.5 * elapsed) ** 2)
        base.extend(
            [
                prob[match].sum(),
                prob @ (compat * match),
                prob[match & (old[:, 4] == h[4])].sum(),
            ]
        )
    return base


class Risk:
    def __init__(self, kind):
        self.kind = kind
        self.history = []

    def step(self, x, m, w, j, dt):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Ожидается положительный интервал в секундах")
        recent = [(a, b, c, t + dt) for a, b, c, t in self.history]
        values = diagnostics(x, m, w, j, recent, self.kind)
        self.history = [(m, w, j, 0.0), *recent[:2]]
        return values


def build(split, source, kind):
    if source in ("pair", "cov", "dist"):
        results = np.load(Z / split / (source + "_extra.npz"))
        return diagnostics_batch(split, results["j"], results["w"], kind)
    results = np.load(Z / split / "paths_output.npz")
    j = results[source][:, 0].astype(int)
    weights = results[source + "_weights"]
    return diagnostics_batch(split, j, weights, kind)


def diagnostics_batch(split, j, weights, kind):
    out = []
    sel = []
    t = time.perf_counter()
    for path in sorted((Z / split).glob("??.npz")):
        batch = np.load(path)
        risk = Risk(kind)
        for x, m, dt in zip(batch["x"], batch["m"], batch["dt"], strict=True):
            i = len(out)
            out.append(risk.step(x, m, weights[i], j[i], dt))
            sel.append(m[j[i]])
    sel = np.array(sel)
    use = (sel[:, 0] > 0) & (sel[:, 9] >= 0)
    return np.array(out), j, sel, use, time.perf_counter() - t


def fit(source, kind):
    from sklearn.ensemble import ExtraTreesClassifier

    features = []
    labels = []
    for split in ("dev", "test"):
        x, _, sel, use, _ = build(split, source, kind)
        y = np.load(Z / split / "truth.npy")
        d = np.linalg.norm(y[:, 1:3] - sel[:, 2:4], axis=1) * y[:, 4]
        good = (y[:, 0] == sel[:, 1]) & (y[:, 3] == sel[:, 4]) & (d <= 0.25)
        features.append(x[use])
        labels.append(good[use])
    return ExtraTreesClassifier(
        n_estimators=160, min_samples_leaf=12, random_state=21173, n_jobs=2
    ).fit(np.vstack(features), np.concatenate(labels))


def run(stage):
    import joblib

    if stage == "fit":
        for name, (source, kind) in VARIANTS.items():
            joblib.dump(fit(source, kind), Z / (name + ".joblib"))
            print(name, flush=True)
        return
    results = {}
    for name, (source, kind) in VARIANTS.items():
        clf = joblib.load(Z / (name + ".joblib"))
        x, j, _, use, tm = build(stage, source, kind)
        p = np.zeros(len(j))
        t = time.perf_counter()
        p[use] = clf.predict_proba(x[use])[:, 1]
        results[name + "_ms"] = 1000 * (tm + time.perf_counter() - t) / len(j)
        results[name] = np.c_[j, p]
    np.savez(Z / stage / "reliability.npz", **results)


def forest(model, features):
    features = np.asarray(features, dtype="f")
    k = model["starts"].copy()
    while True:
        f = model["feature"][k]
        sel = f >= 0
        if not sel.any():
            break
        j = k[sel]
        k[sel] = np.where(
            features[f[sel]] <= model["threshold"][j],
            model["left"][j],
            model["right"][j],
        )
    return float(model["prob"][k].mean())


if __name__ == "__main__":
    run(sys.argv[1])
