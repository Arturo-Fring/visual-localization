"""Контроль разделения данных и совпадающих пикселей."""

import hashlib
import json

import cv2
import numpy as np
from cache_guard import numbered
from frame import D, H
from scipy.spatial import cKDTree


def audit():
    sets = {}
    info = {}
    p = np.load(H / "eval/passes.npy").reshape(-1, 5)
    ref = np.load(D / "eval/plan.npz")["poses"]
    q = np.load(H / "eval/offset.npy").reshape(-1, 5)
    reserve = np.load(H / "eval/reserve.npy").reshape(-1, 5)
    sizes = {
        "reference": len(ref),
        "test": len(p),
        "offset": len(q),
        "reserve": len(reserve),
    }
    for name in ("shots", "sight"):
        with np.load(H / (name + ".npz")) as plan:
            sizes[name] = len(plan["ids"])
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
        # Ровно N уникальных хешей ещё не исключают лишнюю копию или пропуск индекса.
        files = (
            numbered(folder, sizes[key])
            if key in sizes
            else sorted(folder.glob("*.png"))
        )
        for f in files:
            x = cv2.imread(str(f))
            assert x.shape == (360, 480, 3)
            digest = hashlib.sha256(x).digest()
            seen.add(digest)
            h.update(digest)
        sets[key] = seen
        info[key] = {"n": len(files), "unique": len(seen), "sha256": h.hexdigest()}
    for name, n in (("reserve", 900), ("offset", 600), ("test", 1200)):
        if sizes[name] != n or len(sets[name]) != n:
            raise ValueError(f"{name} — неполная серия или дубликаты")
        for other, images in sets.items():
            if name != other and not sets[name].isdisjoint(images):
                raise ValueError(f"Совпадающие RGB в {name} и {other}")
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
