"""Дополнительные контроли после повторной серии. Нового теста здесь нет."""

import sys

import numpy as np
from reliability import Z, build
from reliability import fit as fit_risk


def estimate():
    from inference import data, decide, fit, posterior, target

    train, m, _ = data("train")
    models = {
        key: fit(train, m, *target("train", m), key, True)
        for key in ("pair", "cov", "dist")
    }
    for split in ("dev", "test", "repeat"):
        x, m, _ = data(split)
        for key, model in models.items():
            w, _ = posterior(x, m, key, model)
            j, p = decide(m, w)
            np.savez(Z / split / (key + "_extra.npz"), w=w, j=j, p=p)


def evaluate():
    result = {}
    for source in ("pair", "cov", "dist"):
        for kind in ("none", "hard", "soft"):
            clf = fit_risk(source, kind)
            x, j, _, use, _ = build("repeat", source, kind)
            p = np.zeros(len(j))
            p[use] = clf.predict_proba(x[use])[:, 1]
            result[source + "_" + kind] = np.c_[j, p]
    np.savez(Z / "repeat/extra.npz", **result)


if __name__ == "__main__":
    if sys.argv[1] == "estimate":
        estimate()
    else:
        evaluate()
