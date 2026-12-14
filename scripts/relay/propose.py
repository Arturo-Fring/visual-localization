"""Журнал независимых локальных регистраций. Все измерения до решающего правила."""

import sys
import time
from multiprocessing import get_context

import cv2
import numpy as np
from solve import Mapper
from visual import ROOT, read


def image_file(name, i):
    if name in ("cut", "east", "blind_filter"):
        name = "blind"
    if name.startswith("room-"):
        return ROOT.parent / "studio/drives" / name[5:] / "rgb" / f"{i:05}.png"
    if name.startswith("ood-"):
        return ROOT.parent / "studio/drives" / name[4:] / "rgb" / f"{i:05}.png"
    return ROOT / name / f"{i:05}.png"


def task(i):
    start = time.monotonic()
    rgb = cv2.imread(str(image_file(split, i)), 0)
    p = features["p"][off[i] : off[i + 1]]
    h, _ = mapper.solve(rgb, p, {k: v[i] for k, v in matches.items()})
    return h, 1000 * (time.monotonic() - start)


def run(name, workers):
    global split, features, off, matches
    split = name
    matches = dict(np.load(ROOT / "matches" / (name + ".npz")))
    features = read(name, ["p", "counts"])
    off = np.r_[0, np.cumsum(features["counts"])]
    n = len(off) - 1
    assert n == len(matches["view"])
    start = time.monotonic()
    with get_context("fork").Pool(workers) as pool:
        results = list(pool.imap(task, range(n), chunksize=12))
    h, ms = zip(*results, strict=True)
    lengths = np.array(list(map(len, h)))
    flat = np.vstack(h)
    assert np.isfinite(flat).all()
    np.savez(ROOT / (name + ".npz"), h=flat, lengths=lengths, ms=ms)
    print(
        name,
        n,
        len(flat),
        np.percentile(ms, [50, 90]),
        "wall",
        time.monotonic() - start,
        flush=True,
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    mapper = Mapper()
    for name in sys.argv[1:]:
        run(name, 6)
