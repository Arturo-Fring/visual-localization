"""Перенос деревьев из окружения обучения без зависимости от версии sklearn в потоке."""

import joblib
import numpy as np
from reliability import Z


def arrays(clf):
    trees = [t.tree_ for t in clf.estimators_]
    starts = np.cumsum([0] + [t.node_count for t in trees[:-1]])
    left = np.concatenate(
        [t.children_left + i for i, t in zip(starts, trees, strict=True)]
    )
    right = np.concatenate(
        [t.children_right + i for i, t in zip(starts, trees, strict=True)]
    )
    feature = np.concatenate([t.feature for t in trees])
    threshold = np.concatenate([t.threshold for t in trees])
    values = np.concatenate([t.value[:, 0] for t in trees])
    prob = values[:, 1] / values.sum(1)
    return {
        "starts": starts,
        "left": left,
        "right": right,
        "feature": feature,
        "threshold": threshold,
        "prob": prob,
    }


def export():
    clf = joblib.load(Z / "soft.joblib")
    np.savez_compressed(
        Z / "online.npz", flow=np.load(Z / "paths.npz")["flow"], **arrays(clf)
    )


if __name__ == "__main__":
    export()
