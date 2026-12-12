"""Разведочный анализ после раскрытия. Цена исключения окрестности стен."""

import json

import numpy as np
from common import D
from grid_score import classify, stats
from scipy.spatial import cKDTree


def run():
    data = np.load(D / "cells_refine_pix_mv3.npz")
    gt = np.load(D / "eval/slice.npz")
    free, hit = classify(data["votes"])
    xy = data["xy"]
    dist = cKDTree(xy[hit]).query(xy)[0]
    out = {}
    for radius in [0, 1, 2, 3]:
        votes = data["votes"].copy()
        votes[free & (dist <= radius)] = 0
        out[radius] = stats(xy, votes, gt["xy"], gt["votes"])
        print(
            D.name, radius, out[radius]["false_clear"], round(out[radius]["recall"], 3)
        )
    (D / "eval/margin.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    run()
