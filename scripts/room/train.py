"""Единая шкала качества по старым проходам, без дообучения на проверочных сценах."""

import numpy as np
from decision import VARIANTS, allowed, indices, matrix, records
from labels import Labels
from room_data import ROOT
from scipy.optimize import minimize
from scipy.special import expit


def fit(x, y):
    # Нормированные признаки, единичная гауссова регуляризация коэффициентов.
    mean = x.mean(0)
    scale = x.std(0).clip(1e-5)
    z = np.c_[np.ones(len(x)), (x - mean) / scale]

    def loss(w):
        a = z @ w
        return np.sum(np.logaddexp(0, a) - y * a) + 0.5 * w @ w, z.T @ (
            expit(a) - y
        ) + w

    opt = minimize(loss, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B")
    if not opt.success:
        raise RuntimeError(opt.message)
    w = opt.x[1:] / scale
    return np.r_[opt.x[0] - mean @ w, w]


def train():
    x, y, available = [], [], []
    for mode in ("stereo", "sensor"):
        labels = Labels(mode, "dev")
        for clip, order in zip(records(mode, "dev"), labels.clips, strict=True):
            for frame, features, (s, i) in zip(clip, matrix(clip), order, strict=True):
                x.append(features)
                known = labels.target(s, i) >= 0
                for h in frame["h"]:
                    y.append(known and labels.error(s, i, h)[0] <= 0.5)
                    available.append([allowed(h, v) for v in VARIANTS])
    x = np.vstack(x)
    y = np.array(y, dtype=float)
    print(len(x), y.mean())
    model = {}
    for v, use in zip(VARIANTS, np.array(available).T, strict=True):
        w = np.zeros(x.shape[1] + 1)
        cols = indices(v)
        w[np.r_[True, cols]] = fit(x[use][:, cols], y[use])
        model[v] = w
    np.savez(ROOT / "weights.npz", **model)


if __name__ == "__main__":
    train()
