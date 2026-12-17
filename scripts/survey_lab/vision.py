"""CPU descriptors and geometry shared by mapping and RGB localization."""

import time
from functools import lru_cache

import cv2
import numpy as np
from inputs import ROOT


@lru_cache(None)
def xfeat():
    import torch
    from modules.xfeat import XFeat

    torch.set_num_threads(2)
    return XFeat(top_k=512)


def extract(image, kind):
    if kind == "xfeat":
        row = xfeat().detectAndCompute(image)[0]
        return row["keypoints"].cpu().numpy(), row["descriptors"].cpu().numpy()
    if kind == "sift":
        from features import local

        return local(image[:, :, ::-1])
    raise ValueError(kind)


def features(frames, i, kind):
    path = (
        ROOT
        / "cache"
        / kind
        / frames.site
        / (frames.stream or ("query" if frames.query else "map"))
        / f"{i}.npz"
    )
    if not path.exists():
        start = time.perf_counter()
        p, d = extract(frames.rgb(i), kind)
        elapsed = time.perf_counter() - start
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, p=p, d=d.astype("e"), seconds=elapsed)
        tmp.replace(path)
    with np.load(path) as a:
        return a["p"], a["d"].astype("f"), float(a["seconds"])


def lift(p, z, K):
    x, y = np.rint(p).astype(int).T
    depth = z[y.clip(0, 359), x.clip(0, 479)]
    return (np.c_[p, np.ones(len(p))] @ np.linalg.inv(K).T) * depth[:, None]


def move(x, T):
    return x @ T[:3, :3].T + T[:3, 3]


def match(d, e):
    if min(len(d), len(e)) < 6:
        return np.empty((0, 2), int)
    sim = d @ e.T
    best = sim.argmax(1)
    ids = np.where((sim.argmax(0)[best] == np.arange(len(d))) & (sim.max(1) > 0.65))[0]
    return np.c_[ids, best[ids]]


def solve(x, p, K, *, method=cv2.SOLVEPNP_EPNP):
    if len(x) < 7:
        return None
    ok, r, t, idx = cv2.solvePnPRansac(
        x,
        p.astype(float),
        K,
        None,
        iterationsCount=120,
        reprojectionError=3.0,
        confidence=0.999,
        flags=method,
    )
    if not ok or idx is None or len(idx) < 7:
        return None
    keep = idx.ravel()
    r, t = cv2.solvePnPRefineLM(x[keep], p[keep].astype(float), K, None, r, t)
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(r)[0].T
    T[:3, 3] = -T[:3, :3] @ t.ravel()
    q = move(x, np.linalg.inv(T)) @ K.T
    err = np.linalg.norm(q[:, :2] / q[:, 2:].clip(0.001) - p, axis=1)
    keep = np.where((q[:, 2] > 0.1) & (err < 3))[0]
    if len(keep) < 7 or not np.isfinite(T).all():
        return None
    return T, keep, float(np.median(err[keep]))


def angle(T):
    return np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1)))


if __name__ == "__main__":
    import sys

    from inputs import Frames

    for site in sys.argv[2:]:
        for query in (False, True):
            frames = Frames(site, query)
            ids = frames.queries() if query else frames.survey()
            times = [features(frames, i, sys.argv[1])[2] for i in ids]
            print(site, query, len(ids), np.median(times), flush=True)
