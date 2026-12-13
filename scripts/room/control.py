"""Жёсткая привязка без подгонки масштаба. Использовать только в оценке."""

import numpy as np
from assess import fit, trajectory
from room_data import bundle, source


def survey_truth(site):
    p = source(site) / "eval"
    return (
        np.load(p / "plan.npz")["poses"]
        if site == "court"
        else np.load(p / "survey.npy")
    )


def align(mode, site):
    f = np.load(bundle(mode, site) / "frame.npz")
    actual = survey_truth(site)[f["ids"]]
    x = f["xyz"]
    r, t, _ = fit(x[:, :2], actual[:, :2])
    R = np.eye(3)
    R[:2, :2] = r
    return (
        R,
        np.r_[t, np.median(actual[:, 2] - x[:, 2])],
        trajectory(x[:, :2], actual[:, :2]),
    )
