"""Рёбра между двумя запросами из RGB, независимые от победителя поиска."""

import sys
import time
from multiprocessing import get_context

import cv2
import numpy as np
from propose import image_file
from track import flow
from visual import ROOT


def correspond(last, current):
    if last is None or cv2.minMaxLoc(current)[0] == cv2.minMaxLoc(current)[1]:
        return np.empty((0, 4), "f")
    p = cv2.goodFeaturesToTrack(last, 256, 0.005, 12, blockSize=5)
    if p is None:
        return np.empty((0, 4), "f")
    p = p.reshape(-1, 2)
    uv, ok = flow(last, current, p)
    return np.c_[p[ok], uv[ok]]


def batch(job):
    split, start, end = job
    last = None
    if start:
        last = cv2.imread(str(image_file(split, start - 1)), 0)
    pairs = []
    for i in range(start, end):
        image = cv2.imread(str(image_file(split, i)), 0)
        if image is None:
            raise FileNotFoundError(image_file(split, i))
        pairs.append(correspond(last, image))
        last = image
    return pairs


def build(split):
    t = time.monotonic()
    n = (
        len(np.load(ROOT / f"seq_{split}.npz")["dt"])
        if (ROOT / f"seq_{split}.npz").exists()
        else len(np.load(ROOT / split / "dt.npy"))
    )
    jobs = [(split, i, min(n, i + 96)) for i in range(0, n, 96)]
    with get_context("fork").Pool(5) as pool:
        pairs = [a for group in pool.imap(batch, jobs) for a in group]
    np.savez(
        ROOT / f"optical_{split}.npz",
        edges=np.vstack(pairs),
        off=np.r_[0, np.cumsum(list(map(len, pairs)))],
    )
    print(split, n, round(time.monotonic() - t, 1), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for name in sys.argv[1:]:
        build(name)
