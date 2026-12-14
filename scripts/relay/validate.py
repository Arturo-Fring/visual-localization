"""Контроль разделения компонент, дублей и происхождения артефактов."""

import json

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from visual import ROOT, batches


def hashes(name):
    x = np.concatenate([b["hashes"] for b in batches(name)])
    return set(x), len(x)


def check():
    out = {}
    a = np.load(ROOT / "eval/world.npz")
    vertices = a["xyz"]
    i, j = a["edges"].T
    g = csr_matrix((np.ones(len(i)), (i, j)), shape=(len(vertices),) * 2)
    d = dijkstra(g, indices=a["stations"], min_only=True)
    assert d.max() <= 2 and len(d) == 4980
    out["cover"] = np.bincount(d.astype(int)).tolist()
    all_images, n = hashes("world")
    assert n == 5700
    groups = set()
    q = a["poses"]
    for name in ["train", "dev", "test"]:
        f = np.load(ROOT / "eval" / (name + ".npz"))
        ims, n = hashes(name)
        assert not all_images & ims
        assert n == len(ims) == len(f["poses"]) == len(np.load(ROOT / name / "dt.npy"))
        assert cKDTree(q).query(f["poses"])[0].min() > 1e-8
        q = np.vstack([q, f["poses"]])
        unique = set(f["group"])
        assert not unique & groups
        all_images.update(ims)
        groups.update(unique)
        out[name] = {"images": n, "components": len(unique), "clips": n // 80}
    assert groups == set(a["comp"])
    for name in ["aug", "noisy", "stress"]:
        ims, n = hashes(name)
        assert not all_images & ims
        # В диагностических клипах единственный общий кадр — заданная сплошная заслонка.
        assert n - len(ims) == 6 * (n // 80) - 1
    f = np.load(ROOT / "eval/repeat.npz")
    ims, n = hashes("repeat")
    assert (
        n == len(f["poses"]) == 7200
        and len(ims) == n - 360 + 1
        and not all_images & ims
    )
    assert cKDTree(q).query(f["poses"])[0].min() > 1e-8
    assert set(f["group"]) == unique and np.all(
        np.unique(f["group"], return_counts=True)[1] == 240
    )
    out["repeat"] = {
        "images": n,
        "components": len(unique),
        "clips": n // 80,
        "covered": 360,
    }
    print(out)
    (ROOT / "eval/separation.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    check()
