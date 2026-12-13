"""Обучение только на Mid. Прогноз всей карты сохраняется до обращения к тестовым позам."""

import json
import sys

import numpy as np
from field_data import BASE, N_DIR, RINGS, ROOT, SITES, THIRD
from scipy.spatial import cKDTree
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def lookup(table, xy, yaw):
    _, idx = cKDTree(table["centers"][:, :2]).query(xy)
    return idx, np.rint(yaw * len(table["angles"]) / (2 * np.pi)).astype(int) % len(
        table["angles"]
    )


def predictions(rows, site):
    f = np.load(ROOT.parent / "topology" / site / "frame.npz")
    raw = np.array([v["center"] if v["n"] else [np.nan] * 3 for v in rows])
    return (raw @ f["basis"] * f["scale"] - f["center"])[:, :2]


def labels(site, folder, source=ROOT):
    p = source / site
    old = ROOT.parent / "topology" / site
    if folder == "probes":
        data = np.load(p / "eval/probes.npz")
        xy, yaw, scale = data["xy"], data["yaw"], data["scale"]
        rows = json.loads((p / "base.json").read_text())
    else:
        cfg = np.load(old / "eval/physical.npz")
        poses = np.load(old / f"eval/{folder}.npy").reshape(-1, 5)
        scale = cfg["scale"]
        xy = (poses[:, :2] - cfg["translation"]) @ cfg["rot"].T / scale
        yaw = poses[:, 3] - np.arctan2(cfg["rot"][0, 1], cfg["rot"][0, 0])
        rows = json.loads(
            (
                old / ("pnp.json" if folder == "passes" else f"{folder}_pnp.json")
            ).read_text()
        )
    err = np.linalg.norm(xy - predictions(rows, site), axis=1) * scale
    return xy, yaw, err


def fit_models(version):
    source = ROOT if version == 3 else BASE
    tab = dict(np.load(source / "mid" / "features.npz"))
    xx = []
    yy = []
    for group in ["passes", "offset", "reserve"] + (["probes"] if version >= 2 else []):
        xy, yaw, err = labels("mid", group, BASE)
        take = slice(RINGS * N_DIR) if group == "probes" else slice(None)
        xx.append(tab["x"][lookup(tab, xy, yaw)][take])
        yy.append(err[take] < 0.25)
    x, y = np.vstack(xx), np.concatenate(yy)
    groups = {
        "coverage": [0],
        "tracks": [6],
        "fisher": [12],
        "weighted": [8],
        "pose": [0, 1, 2, 3],
        "geometry": list(range(6, 18)),
        "full": list(range(x.shape[1])),
        "no_dino": [j for j in range(x.shape[1]) if j not in (4, 5)],
    }
    print("train", len(y), y.mean())
    models = {}
    for k, j in groups.items():
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
        clf.fit(np.arcsinh(x[:, j]), y)
        models[k] = (j, clf)
        if k in ("pose", "full", "geometry", "no_dino"):
            clf = ExtraTreesClassifier(
                n_estimators=180, min_samples_leaf=12, random_state=881, n_jobs=2
            )
            models[k + "_trees"] = (j, clf.fit(np.arcsinh(x[:, j]), y))
    return models, x.shape[1], y.mean()


def fit(version):
    models, width, rate = fit_models(version)
    for site in SITES:
        p = ROOT / site
        table = np.load(p / "features.npz")
        features = table["x"]
        q = features.reshape(-1, width)
        out = {"constant": np.full(features.shape[:2], rate)}
        for k, (j, clf) in models.items():
            out[k] = clf.predict_proba(np.arcsinh(q[:, j]))[:, 1].reshape(
                features.shape[:2]
            )
        if THIRD and version == 2:
            np.savez(p / "halo.npz", **out)
        else:
            np.savez(p / f"forecast{version}.npz", **out)


if __name__ == "__main__":
    fit(int(sys.argv[1]))
