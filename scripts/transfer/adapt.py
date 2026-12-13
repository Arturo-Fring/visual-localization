"""Обучение на dev и неизменяемый выбор кандидата по его собственным признакам."""

import sys
import time

import numpy as np
from boundary import BANK, TAGS, N
from workspace import KNOWN, ROOT, clips, sites

BASE = ROOT / "metric"
MODES = (
    "winner",
    "pair",
    "frame",
    "temporal",
    "graph",
    "no_field",
    "no_semantic",
    "context",
    *TAGS,
    "mixed",
)


def read(folder):
    rows = []
    for f in sorted(folder.glob("clip??.npz")):
        with np.load(f) as z:
            rows.append({k: z[k] for k in ("m", "x", "j", "diagnostic")})
    assert len(rows) == len(clips(folder.name))
    return {k: np.concatenate([row[k] for row in rows]) for k in rows[0]}


def refs(root=BASE):
    table = []
    for k, s in enumerate(KNOWN):
        h = root / "topology" / s
        f = np.load(h / "frame.npz")
        xy = f["xyz"][:, :2]
        ij = np.rint((xy - f["origin"]) / 0.1).astype(int)
        address = np.load(h / "regions.npz")["labels"][tuple(ij.T)]
        table.append(
            np.c_[np.full(len(xy), k), address, xy, np.ones(len(xy)), address >= 0]
        )
    return np.vstack(table)


def context(split, root=BASE):
    bank = np.load(BANK / "appearance.npz")["vec"]
    assert len(bank) == len(TAGS) * N * 2
    sim = {}
    extra = {}
    for s in sites(split):
        sim[s] = np.load(root / split / s / "sim.npy")
        extra[s] = (
            np.load(ROOT / split / s / "appearance.npz")["vec"] @ bank.T
        ).reshape(len(sim[s]), len(TAGS), N * 2)
    order = [k for c in clips(split) for k in c]
    ref = np.stack([sim[s][i] for s, i in order])
    aug = np.stack([extra[s][i] for s, i in order])
    return refs(root)[ref.argmax(1)], ref.max(1), aug


def candidates(z, mode):
    m = z["m"]
    valid = (m[:, :, 0] > 0) & (m[:, :, 9] >= 0)
    if mode == "winner":
        valid &= np.arange(m.shape[1]) == z["j"][:, None]
    if mode in ("pair", "frame"):
        valid &= m[:, :, 6] == 0
    if mode == "pair":
        valid &= m[:, :, 5] < 2
    i, j = np.where(valid)
    x = z["x"][i, j]
    if mode == "winner":
        x = z["diagnostic"][i]
    if mode in ("frame", "pair"):
        x = x[:, :20]
    if mode == "temporal":
        x = x[:, :24]
    if mode == "no_field":
        x = np.delete(x, [15, 16], axis=1)
    if mode == "no_semantic":
        x = np.delete(x, 19, axis=1)
    return i, j, x


def features(z, mode, reference, aug):
    i, j, x = candidates(z, mode)
    if mode in (*TAGS, "context", "mixed"):
        x = np.c_[x, reference[i]]
        if mode == "mixed":
            extra = aug[:, [0, 2], :N].max(2)
        elif mode != "context":
            extra = aug[:, [TAGS.index(mode)]].max(2)
        if mode != "context":
            x = np.c_[x, extra[i], extra[i] - reference[i, None]]
    return i, j, x


def target(z):
    y = np.load(BASE / "dev/truth.npy")
    m = z["m"]
    return (
        (m[:, :, 1] == y[:, None, 0])
        & (m[:, :, 9] >= 0)
        & (m[:, :, 4] == y[:, None, 3])
        & (y[:, None, 3] >= 0)
        & (np.linalg.norm(m[:, :, 2:4] - y[:, None, 1:3], axis=2) <= 0.25)
    )


def fit():
    import joblib
    from export_model import arrays
    from sklearn.ensemble import ExtraTreesClassifier

    z = read(BASE / "dev")
    y = target(z)
    _, reference, aug = context("dev")
    for mode in MODES:
        i, j, x = features(z, mode, reference, aug)
        clf = ExtraTreesClassifier(
            n_estimators=128, min_samples_leaf=12, random_state=21173, n_jobs=4
        ).fit(x, y[i, j])
        joblib.dump(clf, BASE / (mode + ".joblib"), compress=2)
        if mode in ("graph", "temporal"):
            np.savez_compressed(BASE / (mode + ".npz"), **arrays(clf))
        print(mode, len(i), x.shape[1], round(y[i, j].mean(), 3), flush=True)


def predict(split, root=BASE):
    import joblib

    folder = root / split
    z = read(folder)
    salad, reference, aug = context(split, root)
    results = {"SALAD": salad}
    scores = {}
    for mode in MODES:
        clf = joblib.load(BASE / (mode + ".joblib"))
        t = time.perf_counter()
        i, j, x = features(z, mode, reference, aug)
        p = np.zeros(z["m"].shape[:2])
        p[i, j] = clf.predict_proba(x)[:, 1]
        k = p.argmax(1)
        h = z["m"][np.arange(len(k)), k]
        results[mode] = np.c_[h[:, [1, 4, 2, 3, 0]], p.max(1)]
        scores[mode] = p
        print(
            split,
            mode,
            int((p.max(1) >= 0.8).sum()),
            round(1000 * (time.perf_counter() - t) / len(k), 3),
            flush=True,
        )
    np.savez(folder / "adapt.npz", **results)
    np.savez_compressed(folder / "scores.npz", **scores)


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit()
    else:
        predict(sys.argv[1], ROOT / sys.argv[2] if len(sys.argv) > 2 else BASE)
