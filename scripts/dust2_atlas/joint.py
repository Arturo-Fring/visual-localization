"""Два независимых пространства дескрипторов, одна геометрическая проверка."""

import json

import cv2
import numpy as np
import torch
from blend import xfeature
from common import D, K, key
from locate import CameraMap
from locator import solve


def matches(bank, p, d):
    ix, ratio = bank.match(d)
    ids = np.argsort(ratio)[: max(35, int((ratio < 0.87).sum()))]
    return np.c_[p[ids], bank.xyz[ix[ids]], bank.track[ix[ids]], ratio[ids]]


def joint(a, b):
    pairs = np.vstack([a, b])
    pairs = pairs[pairs[:, 6].argsort()]
    pairs = pairs[np.sort(np.unique(pairs[:, 5], return_index=True)[1])]
    q, xyz = pairs[:, :2].astype("f"), pairs[:, 2:5].astype("f")
    cv2.setRNGSeed(443)
    sol = solve(q, xyz, K)
    if sol is None:
        return {"n": 0}
    center, r, inl, err = sol
    spread = (
        np.linalg.svd(xyz[inl] - xyz[inl].mean(0), compute_uv=False)[-1]
        / np.sqrt(len(inl))
        / root.unit
    )
    dist = np.linalg.norm(root.c - center, axis=1).min() / root.unit
    if spread < 0.001 or len(inl) < 10 or dist > 0.18 or -r[1] @ root.up < 0.85:
        return {"n": 0}
    return {
        "n": len(inl),
        "center": center.tolist(),
        "R": r.tolist(),
        "err": err,
        "uv": q[inl].round(2).tolist(),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    root = CameraMap("clean", "safe")
    net = CameraMap("clearnet", "safe")
    for split in ["queries", "stress"]:
        plain = json.loads((D / "clean" / f"{split}.json").read_text())
        results = [
            joint(matches(root, *key(i, split)), matches(net, *xfeature(split, i)))
            for i in range(len(plain))
        ]
        for name, rows in [
            ("joint", results),
            (
                "rescue",
                [a if a["n"] else b for a, b in zip(plain, results, strict=True)],
            ),
        ]:
            out = D / name
            out.mkdir(exist_ok=True)
            link = out / "sparse.npz"
            if not link.exists():
                link.symlink_to("../clean/sparse.npz")
            (out / f"{split}.json").write_text(json.dumps(rows))
