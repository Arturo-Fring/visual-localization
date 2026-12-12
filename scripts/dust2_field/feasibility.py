"""Какова вероятность вернуться с зарегистрированной парой, если выбрать эту станцию."""

import shutil

import numpy as np
from field_data import BASE, ROOT, SECOND
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def attributes(site):
    p = BASE / site
    x = np.load(p / "features.npz")["x"]
    f = np.load(p / "forecast2.npz")["full_trees"]
    return np.c_[x[:, 0, 18:20], np.log1p(x[:, :, 8].mean(1)), f.max(1), f.mean(1)]


def fit():
    assert SECOND
    p = BASE / "mid"
    plan = np.load(p / "actions.npz")
    idx = []
    target = []
    for mode in ("risk", "cover", "random"):
        jobs = plan[mode]
        idx.extend(jobs[:, 0])
        target.extend(
            np.isin(np.arange(len(jobs)), np.load(p / f"poses_{mode}.npz")["order"])
        )
    model = make_pipeline(StandardScaler(), LogisticRegression()).fit(
        attributes("mid")[idx], target
    )
    for site in ("court", "vault"):
        dest = ROOT / site
        dest.mkdir(exist_ok=True, parents=True)
        for f in (
            "features.npz",
            "forecast2.npz",
            "groups.npz",
            "attributes.npz",
            "semantic.npz",
        ):
            shutil.copyfile(BASE / site / f, dest / f)
        pred = model.predict_proba(attributes(site))[:, 1]
        np.save(dest / "feasibility.npy", pred)
        print(site, len(idx), sum(target), np.percentile(pred, [10, 50, 90]))


if __name__ == "__main__":
    fit()
