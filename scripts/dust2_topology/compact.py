"""Сокращение банка при известной геометрии, с одинаковым бюджетом кадров."""

import json
import sys

import cv2
import locate
import locator
import numpy as np
import torch
from cache_guard import Artifact, numbered, signature
from common import D
from frame import H
from locate import CameraMap


def orders(data):
    n = int(data["valid"].sum())
    rng = np.random.default_rng(116)
    views = data["view"]
    tracks = data["track"]
    groups = [set(tracks[views == i].tolist()) for i in np.flatnonzero(data["valid"])]
    left = set(range(n))
    seq = []
    known = set()
    for _ in range(n // 4):
        best = max(sorted(left), key=lambda j: len(groups[j] - known))
        seq.append(best)
        left.remove(best)
        known.update(groups[best])
    return {
        "landmark": np.array(seq),
        "uniform": np.linspace(0, n - 1, n // 4, dtype=int),
        "random": rng.choice(n, n // 4, replace=False),
        "cover": np.load(H / "shots.npz")["order"][: n // 4],
    }


def run(offset=False):
    prefix = "offset_" if offset else ""
    data = np.load(D / "clean/sparse.npz")
    schedule = orders(data)
    np.savez(H / "retained.npz", **schedule)
    # Карта и система единиц те же, меняем только множество наблюдений.
    model = CameraMap("clean", "safe")
    original = {k: getattr(model, k) for k in ["bank", "track", "xyz", "uv", "view"]}
    files = numbered(H / (prefix + "cache"), 600 if offset else 1200, "npz")
    inputs = signature(
        [
            __file__,
            locate.__file__,
            locator.__file__,
            D / "K.npy",
            D / "clean/sparse.npz",
            *files,
        ],
        cv2.__version__,
        torch.__version__,
    )
    for key, order in schedule.items():
        dest = H / f"{prefix}bank_{key}.json"
        cache = Artifact(dest, signature([], inputs, order.tolist()))
        if cache.current():
            continue
        use = np.flatnonzero(
            np.isin(original["view"], np.flatnonzero(data["valid"])[order])
        )
        for k, v in original.items():
            setattr(model, k, v[:, use].contiguous() if k == "bank" else v[use])
        rows = []
        for file in files:
            with np.load(file) as f:
                r = model.predict(f["p"], f["d"])
            r.pop("support", None)
            rows.append(r)
        dest.write_text(json.dumps(rows))
        cache.commit()
        print(D.name, key, len(use), len(set(model.track)), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    run("--offset" in sys.argv)
