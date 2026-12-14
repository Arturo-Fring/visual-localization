"""Адаптер существующих карт ROOM. Ни одного обращения к координатам симулятора."""

import sys

import cv2
import numpy as np
from room_data import bundle, depth, source
from visual import ROOT


def sites(key):
    return (
        [("dust", "court")]
        if key == "court"
        else [("stereo", "office"), ("stereo", "apartment_0")]
    )


def rgb_list(key):
    files = []
    for mode, s in sites(key):
        ids = np.load(bundle(mode, s) / "bank.npz")["ids"]
        files.extend(source(s) / "rgb" / f"{i:05}.png" for i in ids)
    return files


def build(key):
    from features import local
    from scipy.sparse import csr_matrix

    points = []
    tiles = []
    gray = []
    descriptors = []
    centers = []
    edges = []
    maps = []
    ids = []
    for site, (mode, s) in enumerate(sites(key)):
        b = np.load(bundle(mode, s) / "bank.npz")
        n = len(b["ids"])
        K = np.load(bundle(mode, s) / "frame.npz")["K"]
        inv = np.linalg.inv(K).T
        inc = csr_matrix(
            (np.ones(len(b["track"])), (b["view"], b["track"])),
            shape=(n, int(b["track"].max() + 1)),
        )
        shared = (inc @ inc.T).toarray()
        den = np.sqrt(shared.diagonal().clip(1))
        sim = shared / den[:, None] / den[None, :]
        for j in range(n):
            for k in np.argsort(-sim[j])[:24]:
                if k != j and sim[j, k] > 0:
                    edges.append([len(centers) + j, len(centers) + k])
        centers.extend(b["cams"])
        rotations = b["rot"]
        maps.extend([site] * n)
        for j, i in enumerate(b["ids"]):
            ids.append(i)
            f = source(s) / "rgb" / f"{i:05}.png"
            im = cv2.imread(str(f))
            p, d = local(im[:, :, ::-1].copy())
            z = depth(mode, s, i)
            if z.shape != (360, 480):
                z = cv2.resize(z, (480, 360), interpolation=cv2.INTER_NEAREST)
            z = np.nan_to_num(z)
            x, y = np.rint(p).astype(int).T
            value = z[y, x]
            keep = (
                (value > 0.25)
                & (value < 15)
                & ((cv2.dilate(z, None) - cv2.erode(z, None))[y, x] < 0.08 * value)
            )
            sel = np.flatnonzero(keep)[:400]

            def lift(p, depth, inv=inv, rotations=rotations, j=j):
                return ((np.c_[p, np.ones(len(p))] @ inv) * depth[:, None]) @ rotations[
                    j
                ].T

            points.append(lift(p[sel], value[sel]))
            descriptors.append(d[sel].astype("f2"))
            ys, xs = np.mgrid[6:360:12, 6:480:12]
            tiles.append(lift(np.c_[xs.ravel(), ys.ravel()], z[ys, xs].ravel()))
            gray.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[ys, xs].ravel())
        print(mode, s, n, flush=True)
    data = {
        "cams": centers,
        "xyz": np.vstack(points).astype("f"),
        "off": np.r_[0, np.cumsum(list(map(len, points)))],
        "edges": edges,
        "probes": np.array(tiles, "f"),
        "luma": gray,
        "site": maps,
        "K": K,
        "ids": ids,
    }
    np.savez(ROOT / f"room_{key}.npz", **data)
    np.save(ROOT / f"room_{key}_desc.npy", np.vstack(descriptors))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for k in sys.argv[1:]:
        build(k)
