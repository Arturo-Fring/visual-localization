"""Два независимых индекса карт. На входе только RGB, без адреса и времени."""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from cache_guard import digest, signature
from features import local
from locator import Locator

ROOT = Path(".lab/dust2")
Z = ROOT / "lattice"
MAPS = ("court", "vault")


def source(tag):
    if tag.startswith("new"):
        return Z / tag / "rgb", range(1200)
    series, site = tag.split("/")
    return ROOT / series / site / "probes", range(1152, 2352)


class Bank:
    match = Locator.match

    def __init__(self, f):
        self.bank = torch.tensor(
            np.load(f)["d"], device="cuda", dtype=torch.float16
        ).T.contiguous()


def bank_files():
    return [
        f
        for s in MAPS
        for f in (
            ROOT / "atlas" / s / "clean/sparse.npz",
            ROOT / "field" / s / "new_rotate_1.npz",
        )
    ]


def banks():
    return [Bank(f) for f in bank_files()]


def encode(models, p, d):
    result = [m.match(d) for m in models]
    return {
        "p": p,
        "d": d,
        "ix": np.array([v[0] for v in result], dtype="i4"),
        "ratio": np.array([v[1] for v in result]),
    }


def run(tags):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    models = banks()
    # Изменение порядка треков делает даже при том же RGB старые индексы опасными.
    bank_key = signature(
        [
            *bank_files(),
            "scripts/dust2_anchor/features.py",
            "scripts/dust2_anchor/locator.py",
        ],
        "rootsift-1",
    )
    for tag in tags:
        folder, ids = source(tag)
        dest = Z / tag / "matches"
        dest.mkdir(exist_ok=True, parents=True)
        for j, i in enumerate(ids):
            path = folder / f"{i:05}.png"
            key = digest(path)
            file = dest / f"{j:05}.npz"
            if file.exists():
                with np.load(file) as old:
                    if str(old["key"]) == key and str(old.get("banks", "")) == bank_key:
                        continue
            t = time.perf_counter()
            if tag.startswith("new"):
                p, d = local(cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB))
            else:
                with np.load(folder.parent / "keys" / f"{i:05}.npz") as data:
                    assert str(data["key"]) == key
                    p, d = data["p"], data["d"]
            t1 = time.perf_counter()
            out = encode(models, p, d)
            np.savez(
                dest / "next.npz",
                **out,
                key=key,
                banks=bank_key,
                ms=np.array([t1 - t, time.perf_counter() - t1]) * 1000,
            )
            (dest / "next.npz").replace(file)
            if j % 300 == 0:
                print(tag, j, flush=True)


if __name__ == "__main__":
    run(sys.argv[1:])
