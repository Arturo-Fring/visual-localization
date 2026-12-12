"""Проверка независимости и контрольные суммы декодированных потоков."""

import hashlib
import json

import numpy as np
from common import D, rgb
from scipy.spatial import cKDTree


def check():
    a = np.load(D / "eval/plan.npz")
    q = a["queries"]
    edges = set(map(tuple, a["edges"]))
    assert len(edges) == len(q) and not edges.intersection(map(tuple, a["used"]))
    dist = cKDTree(a["poses"][:, :2]).query(q[:, :2])[0]
    assert min(dist) >= 0.38
    info = {
        "vertices": len(a["vertices"]),
        "places": len(set(a["labels"])),
        "cut": int(a["cut"]),
        "source": str(a["source"]),
        "min_dist": float(min(dist)),
    }
    seen = set()
    for folder in ["rgb", "queries", "stress"]:
        n = len(a["poses"] if folder == "rgb" else q)
        assert len(list((D / folder).glob("*.png"))) == n
        stream = hashlib.sha256()
        hashes = set()
        for i in range(n):
            im = rgb(i, folder)
            assert im.shape == (360, 480, 3)
            h = hashlib.sha256(im).digest()
            hashes.add(h)
            stream.update(h)
        assert not hashes.intersection(seen)
        seen.update(hashes)
        info[folder] = {"n": n, "unique": len(hashes), "digest": stream.hexdigest()}
    print(D, info, flush=True)
    (D / "eval/audit.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    check()
