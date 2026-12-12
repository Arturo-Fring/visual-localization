"""Запрос RGB в собственной системе карты. Без сети, масштаба и поз симулятора."""

import json
import sys
import time

import cv2
import numpy as np
import torch
from common import D, K
from features import local, read
from locator import Locator, solve


def query(split):
    if split.startswith("fresh"):
        return sorted(
            (D / "queries").glob("s*.png" if split.endswith("stress") else "[0-9]*.png")
        )
    return sorted((D.parent / "anchor" / split).glob("*.png"))


def cached(f):
    if f.parent != D / "queries":
        return read(f)
    cache = D / "qkeys" / (f.stem + ".npz")
    if not cache.exists():
        cache.parent.mkdir(exist_ok=True)
        p, d = local(cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB))
        np.savez(cache, p=p, d=d)
    with np.load(cache) as data:
        return data["p"], data["d"]


class CameraMap:
    match = Locator.match

    def __init__(self, tag, mode):
        data = np.load(D / tag / "sparse.npz")
        self.mode = mode
        self.ids = data["ids"]
        T = data["T"]
        self.c = T[data["valid"], :, 3]
        self.up = -np.median(T[data["valid"], :, 1], axis=0)
        self.up /= np.linalg.norm(self.up)
        self.unit = np.linalg.norm(np.ptp(self.c, axis=0))
        v = data["view"]
        pts = data["xyz"]
        mask = np.ones(len(pts), bool)
        if mode in ("high", "checked"):
            mask &= (pts - T[v, :, 3]) @ self.up > -0.006 * self.unit
            mask &= data["error"] < 1.6
        self.view = v[mask]
        self.xyz = pts[mask].astype("f")
        self.uv = data["uv"][mask]
        self.track = data["track"][mask]
        desc = data["d"][mask]
        if mode == "mean":
            tracks, first, inv = np.unique(
                self.track, return_index=True, return_inverse=True
            )
            bank = np.zeros((len(first), 128), "f")
            np.add.at(bank, inv, desc)
            desc = bank / np.maximum(np.linalg.norm(bank, axis=1, keepdims=True), 1e-8)
            self.track = tracks
            self.xyz = self.xyz[first]
            self.view = self.view[first]
            self.uv = self.uv[first]
        self.bank = torch.tensor(
            desc, device="cuda", dtype=torch.float16
        ).T.contiguous()
        print(
            tag, mode, len(self.view), len(set(self.track)), flush=True, file=sys.stderr
        )

    def locate(self, rgb):
        return self.predict(*local(rgb))

    def predict(self, p, d):
        cv2.setRNGSeed(443)
        ix, ratio = self.match(d)
        ids = np.argsort(ratio)[: max(35, int((ratio < 0.87).sum()))]
        ids = ids[np.unique(self.track[ix[ids]], return_index=True)[1]]
        xyz = self.xyz[ix[ids]]
        q = p[ids]
        sol = solve(q, xyz, K)
        if sol is None:
            return {"n": 0}
        center, r, inl, err = sol
        spread = (
            np.linalg.svd(xyz[inl] - xyz[inl].mean(0), compute_uv=False)[-1]
            / np.sqrt(len(inl))
            / self.unit
        )
        dist = np.linalg.norm(self.c - center, axis=1).min() / self.unit
        if self.mode in ("checked", "safe", "mean") and (
            spread < 0.001 or len(inl) < 10 or dist > 0.18 or -r[1] @ self.up < 0.85
        ):
            return {"n": 0}
        hit = ix[ids[inl]]
        return {
            "n": len(hit),
            "center": center.tolist(),
            "R": r.tolist(),
            "err": err,
            "spread": float(spread),
            "near": float(dist),
            "support": np.c_[
                q[inl], self.xyz[hit], self.ids[self.view[hit]], self.uv[hit]
            ]
            .round(5)
            .tolist(),
        }


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    for tag in sys.argv[1].split(","):
        for mode in sys.argv[2].split(","):
            loc = CameraMap(tag, mode)
            for split in sys.argv[3:]:
                t = time.monotonic()
                ans = [loc.predict(*cached(f)) for f in query(split)]
                print(
                    split,
                    len(ans),
                    sum(bool(a["n"]) for a in ans),
                    time.monotonic() - t,
                    flush=True,
                )
                (D / tag / f"{mode}_{split}.json").write_text(json.dumps(ans))
