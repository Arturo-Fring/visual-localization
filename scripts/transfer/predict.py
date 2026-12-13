"""Перенос Field. Проверка полного совпадения исходной модели до применения."""

import sys
from pathlib import Path

import joblib
import numpy as np
from learn import BASE, fit_models

root = Path(".lab/transfer")
path = root / "field-v2.joblib"
if sys.argv[1] == "freeze":
    models, _, _ = fit_models(2)
    model = models["full_trees"][1]
    for name in ("mid", "court", "vault"):
        p = BASE / name
        x = np.load(p / "features.npz")["x"]
        y = np.load(p / "forecast2.npz")["full_trees"]
        pred = model.predict_proba(np.arcsinh(x.reshape(-1, x.shape[-1])))[
            :, 1
        ].reshape(y.shape)
        np.testing.assert_allclose(pred, y, atol=1.0e-12, rtol=0.0)
        print(name, y.size, np.max(np.abs(pred - y)))
    joblib.dump(model, path, compress=3)
else:
    model = joblib.load(path)
    for name in sys.argv[2:]:
        p = root / sys.argv[1] / "field" / name
        x = np.load(p / "features.npz")["x"]
        pred = model.predict_proba(np.arcsinh(x.reshape(-1, x.shape[-1])))[
            :, 1
        ].reshape(x.shape[:2])
        np.savez(p / "forecast2.npz", full_trees=pred)
        print(name, pred.shape, pred.mean())
