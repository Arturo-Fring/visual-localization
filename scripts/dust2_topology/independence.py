"""Контроль разделения данных и совпадающих пикселей."""

import hashlib
import json

import cv2
import numpy as np
from common import D
from frame import H
from scipy.spatial import cKDTree


def audit():
    sets = {}
    info = {}
    for key, folder in [
        ("reference", D / "rgb"),
        ("old", D / "queries"),
        ("shots", H / "shots"),
        ("sight", H / "sight"),
        ("test", H / "passes"),
        ("offset", H / "offset"),
        ("reserve", H / "reserve"),
    ]:
        h = hashlib.sha256()
        seen = set()
        files = sorted(folder.glob("*.png"))
        for f in files:
            x = cv2.imread(str(f))
            assert x.shape == (360, 480, 3)
            digest = hashlib.sha256(x).digest()
            seen.add(digest)
            h.update(digest)
        sets[key] = seen
        info[key] = {"n": len(files), "unique": len(seen), "sha256": h.hexdigest()}
    assert len(sets["reserve"]) == 900
    assert not sets["reserve"].intersection(
        set.union(*(v for k, v in sets.items() if k != "reserve"))
    )
    assert len(sets["offset"]) == 600
    assert not sets["offset"].intersection(
        set.union(*(v for k, v in sets.items() if k != "offset"))
    )
    assert len(sets["test"]) == 1200
    assert not sets["test"].intersection(
        set.union(*(v for k, v in sets.items() if k != "test"))
    )
    p = np.load(H / "eval/passes.npy").reshape(-1, 5)
    ref = np.load(D / "eval/plan.npz")["poses"]
    q = np.load(H / "eval/offset.npy").reshape(-1, 5)
    reserve = np.load(H / "eval/reserve.npy").reshape(-1, 5)
    extra = cKDTree(ref[:, :2]).query(reserve[:, :2])[0]
    gap = cKDTree(q[:, :2]).query(reserve[:, :2])[0]
    assert min(extra) >= 0.4 and max(extra) <= 2.5 and min(gap) >= 0.18
    info["distance_reserve"] = np.percentile(extra, [0, 25, 50, 75, 100]).tolist()
    info["gap_offset"] = float(min(gap))
    distances = cKDTree(ref[:, :2]).query(q[:, :2])[0]
    assert min(distances) >= 0.5 and max(distances) <= 2
    info["distance_offset"] = np.percentile(distances, [0, 25, 50, 75, 100]).tolist()
    near = cKDTree(ref[:, :2]).query(p[:, :2])[0]
    info["distance_all"] = np.percentile(near, [0, 25, 50, 75, 100]).tolist()
    info["far_38cm"] = int(sum(near >= 0.38))
    info["repeated_additions"] = len(sets["sight"] & sets["shots"])
    assert len(np.unique(p, axis=0)) == len(p)
    (H / "eval/audit.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    audit()
