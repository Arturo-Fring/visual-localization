"""Нелинейный контроль с независимой классификацией решений до выбора лучшего."""

import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

Z = Path(".lab/dust2/lattice")


def read(split):
    records = [dict(np.load(f)) for f in sorted((Z / split).glob("??.npz"))]
    return np.concatenate([r["x"] for r in records]), np.concatenate(
        [r["m"] for r in records]
    )


def mask(m, key):
    v = m[:, :, 0] > 0
    if key == "frame":
        v &= m[:, :, 6] == 0
    if key == "one":
        best = (m[:, :, 0] * (m[:, :, 6] == 0)).argmax(1)
        ix = (np.arange(len(m))[:, None] - m[:, :, 6].astype(int)).clip(0)
        v &= (m[:, :, 6] == 0) | (m[:, :, 8] == best[ix])
    return v


def run(split):
    x, m = read("train")
    test, met = read(split)
    y = np.load(Z / "train/truth.npy")
    d = np.linalg.norm(m[:, :, 2:4] - y[:, None, 1:3], axis=2) * y[:, 4, None]
    hit = (d <= 0.25) & (m[:, :, 1] == y[:, 0, None]) & (m[:, :, 4] == y[:, 3, None])
    output = {}
    for key in ("frame", "one", "chains", "all"):
        valid = mask(m, key)
        k = {"frame": 20, "one": 22, "chains": 22, "all": 29}[key]
        classifier = ExtraTreesClassifier(
            n_estimators=160, min_samples_leaf=12, random_state=21173, n_jobs=2
        )
        classifier.fit(x[valid][:, :k], hit[valid])
        sel = mask(met, key)
        t = time.perf_counter()
        scores = np.zeros(sel.shape)
        scores[sel] = classifier.predict_proba(test[sel][:, :k])[:, 1]
        output[key] = np.c_[scores.argmax(1), scores.max(1)]
        output[key + "_ms"] = (time.perf_counter() - t) * 1000 / len(test)
    np.savez(Z / split / "trees.npz", **output)


if __name__ == "__main__":
    run(sys.argv[1])
