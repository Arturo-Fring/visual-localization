"""Station-local observations, real or projected from measured RGB-D."""

import itertools
import json
from functools import lru_cache

import cv2
import numpy as np
from inputs import ROOT, Frames
from scipy.spatial.transform import Rotation
from vision import extract, features, lift, move


@lru_cache(None)
def detector():
    return cv2.dnn.readNetFromCaffe(
        str(ROOT / "deploy.prototxt"), str(ROOT / "mobile.caffemodel")
    )


def persons(image, p):
    net = detector()
    net.setInput(cv2.dnn.blobFromImage(image, 1 / 127.5, (300, 300), 127.5))
    mask = np.zeros(len(p), bool)
    for _, cls, score, x, y, r, b in net.forward()[0, 0]:
        if cls == 15 and score > 0.45:
            mask |= (
                (p[:, 0] >= 480 * x)
                & (p[:, 0] <= 480 * r)
                & (p[:, 1] >= 360 * y)
                & (p[:, 1] <= 360 * b)
            )
    return mask


def project(frames, ids, poses, target):
    # Nearest surface in each target pixel. Empty rays remain explicitly masked.
    image = np.zeros((360, 480, 3), np.uint8)
    depth = np.zeros((360, 480), np.float32)
    votes = np.zeros_like(depth, dtype=np.uint8)
    for i, T in zip(ids, poses):
        z = frames.depth(i)
        y, x = np.where((z > 0.25) & (z < 10))
        xyz = move(lift(np.c_[x, y], z, frames.K), np.linalg.inv(target) @ T)
        q = xyz @ frames.K.T
        uv = np.rint(q[:, :2] / q[:, 2:].clip(0.001)).astype(int)
        good = (
            (q[:, 2] > 0.2)
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < 480)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < 360)
        )
        ray = uv[good, 1] * 480 + uv[good, 0]
        idx = np.where(good)[0]
        nearest = np.full(depth.size, np.inf)
        np.minimum.at(nearest, ray, q[idx, 2])
        ok = q[idx, 2] == nearest[ray]
        rays, j = ray[ok], idx[ok]
        old = depth.ravel()[rays]
        front = (old == 0) | (q[j, 2] < old - 0.06)
        agree = np.abs(q[j, 2] - old) <= 0.06
        votes.ravel()[rays[front]] = 1
        votes.ravel()[rays[agree]] += 1
        image.reshape(-1, 3)[rays[front]] = frames.rgb(i)[y[j[front]], x[j[front]]]
        depth.ravel()[rays[front]] = q[j[front], 2]
    return image, depth, votes


def synthetic(frames, out, m, indices):
    folder = out / "virtual"
    folder.mkdir(exist_ok=True)
    for a, b in itertools.pairwise(indices):
        if b <= a or ("component" in m and m["component"][a] != m["component"][b]):
            continue
        path = folder / f"{a}-{b}.npz"
        if path.exists():
            continue
        left, right = m["poses"][[a, b]]
        delta = np.linalg.inv(left) @ right
        half = np.eye(4)
        half[:3, :3] = Rotation.from_rotvec(
            0.5 * Rotation.from_matrix(delta[:3, :3]).as_rotvec()
        ).as_matrix()
        half[:3, 3] = delta[:3, 3] / 2
        image, depth, votes = project(
            frames, m["ids"][[a, b]], [left, right], left @ half
        )
        p, d = extract(image, "xfeat")
        support = cv2.boxFilter((votes > 0).astype("f"), -1, (11, 11))
        x, y = np.rint(p).astype(int).T
        use = (support[y, x] > 0.8) & (votes[y, x] > 0)
        np.savez_compressed(
            path,
            p=p[use],
            d=d[use],
            xyz=move(lift(p[use], depth, frames.K), half),
            image=image,
            votes=votes,
            half=half,
        )


def load(site, variant, mode):
    frames = Frames(site)
    frames.alternative = variant
    out = ROOT / site / variant
    m = dict(np.load(out / "map.npz"))
    kind = "sift" if mode == "sift" else "xfeat"
    sparse = mode in ("sparse", "hybrid", "virtual", "budget")
    indices = np.arange(0, len(m["ids"]), 3 if sparse else 1)
    if mode == "budget":
        indices = np.sort(np.r_[indices, indices[:-1] + 1])
    refs = []
    if mode == "stable":
        observed = [set() for _ in m["ids"]]
        for edge in json.loads((out / "links.json").read_text()):
            i, j = edge["i"], edge["j"]
            a, b = np.array(edge["matches"]).T
            observed[i].update(a)
            observed[j].update(b)
    for j in indices:
        i = m["ids"][j]
        p, d, _ = features(frames, i, kind)
        x = lift(p, frames.depth(i), frames.K)
        ok = (x[:, 2] > 0.25) & (x[:, 2] < 10)
        if mode == "semantic" or variant == "masked":
            ok &= ~persons(frames.rgb(i), p)
        if mode == "stable" and len(observed[j]) >= 35:
            idx = np.flatnonzero(ok)
            ok[idx] = np.isin(np.arange(len(idx)), list(observed[j]))
        if mode == "compact":
            ok[np.flatnonzero(ok)[192:]] = False
        refs.append((int(j), False, p[ok], d[ok], x[ok]))
    if mode in ("hybrid", "virtual", "extra"):
        synthetic(frames, out, m, indices)
        if mode == "virtual":
            refs = []
        for a, b in itertools.pairwise(indices):
            if "component" in m and m["component"][a] != m["component"][b]:
                continue
            with np.load(out / "virtual" / f"{a}-{b}.npz") as r:
                if (r["votes"] > 0).mean() >= 0.45 and len(r["d"]) >= 35:
                    refs.append((int(a), True, r["p"], r["d"], r["xyz"]))
    return frames, m, refs, kind
