"""Одни и те же RGB-признаки сравниваются с каждой проверяемой картой."""

import hashlib
import sys
import time

import cv2
import numpy as np
import torch
from features import local
from measure import Bank
from room_data import OLD, ROOT, SITES, bundle, source


def keys(folder, i):
    if folder.name == "queries":
        rgb = cv2.imread(str(folder / f"{i:05}.png"))[:, :, ::-1]
        return local(rgb.copy())
    with np.load(folder / "keys" / f"{i:05}.npz") as f:
        return f["p"], f["d"]


def run(mode, split):
    sites = ["court"] if mode == "dust" else SITES
    paths = [bundle(mode, s) / "bank.npz" for s in sites]
    sig = hashlib.sha256()
    for path in paths:
        with path.open("rb") as f:
            sig.update(hashlib.file_digest(f, "sha256").digest())
    banks = [Bank(p) for p in paths]
    for s in sites if mode == "dust" else [*SITES, "apartment_1"]:
        folder = (
            source(s) / "queries"
            if mode == "dust"
            else (OLD if split == "dev" else ROOT) / split / s
        )
        out = ROOT / "matches" / mode / split
        out.mkdir(exist_ok=True, parents=True)
        name = out / (s + ".npz")
        rows = []
        times = []
        n = (
            len(list(folder.glob("*.png")))
            if mode == "dust"
            else len(list((folder / "rgb").glob("?????.png")))
        )
        for i in range(n):
            p, d = keys(folder, i)
            t = time.perf_counter()
            ix, ratio = map(np.stack, zip(*(b.match(d) for b in banks), strict=True))
            times.append(time.perf_counter() - t)
            rows.append((p, ix.T, ratio.T))
        points, indices, ratios = map(np.vstack, zip(*rows, strict=True))
        np.savez(
            name,
            p=points,
            ix=indices.astype("i4"),
            ratio=ratios.astype("f"),
            ms=np.array(times) * 1000,
            offset=np.cumsum([0] + [len(v[0]) for v in rows]),
            signature=sig.hexdigest(),
        )
        print(mode, s, n, round(sum(times), 2), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    for m in sys.argv[2:]:
        run(m, sys.argv[1])
