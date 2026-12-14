"""Причинная передача 2D–3D связей. Отказ никогда не заменяется прошлой позой."""

import hashlib
import sys
import time
from multiprocessing import get_context

import cv2
import numpy as np
from propose import image_file
from solve import COLUMNS, Mapper, estimate
from visual import ROOT, read


def flow(last, new, p):
    f, ok, _ = cv2.calcOpticalFlowPyrLK(last, new, p, None)
    back, rev, _ = cv2.calcOpticalFlowPyrLK(new, last, f, None)
    keep = (
        (ok.ravel() > 0)
        & (rev.ravel() > 0)
        & (np.linalg.norm(back - p, axis=1) < 1)
        & (f >= 0).all(1)
        & (f < [480, 360]).all(1)
    )
    return f, keep


class Tracker:
    def __init__(self, mapper):
        self.mapper = mapper
        self.parents = []
        self.last = None

    def step(self, gray, p, match, dt):
        h, details = self.mapper.solve(gray, p, match, trace=True)
        branches = list(zip(h, details, strict=True))
        if self.parents:
            points = np.vstack([d[0] for _, d in self.parents]).astype("f")
            uv, ok = flow(self.last, gray, points)
            start = 0
            for prev, d in self.parents:
                n = len(d[0])
                part = slice(start, start + n)
                start += n
                good = ok[part]
                if good.sum() < 6:
                    continue
                q = uv[part][good]
                xyz = d[1][good]
                v = int(prev[1])
                result = estimate(
                    self.mapper.K,
                    q,
                    xyz,
                    np.full(len(q), prev[11]),
                    v,
                    prev[16],
                    0.0,
                    prev[2],
                    np.full(len(q), prev[0]),
                )
                if result is None:
                    continue
                row, R, inside = result
                row[0] = prev[0]
                self.mapper.photo(gray, row, R)
                row[22] = prev[22] + 1
                row[23] = np.linalg.norm(row[3:6] - prev[3:6]) / dt
                branches.append((row, (q[inside], xyz[inside], R, d[3][good][inside])))
        self.last = gray
        self.parents = []
        # Раздельные очереди обеспечивают независимость контрольного метода без графа.
        for kind in (0, 1):
            eligible = [(x, d) for x, d in branches if x[2] == kind and x[22] < 3]
            self.parents.extend(
                sorted(eligible, key=lambda v: -v[0][20])[
                    : 4 if self.mapper.direct_only else 2
                ]
            )
        return np.array([x for x, _ in branches]).reshape(-1, len(COLUMNS)), branches


def clip(bounds, tracker=None):
    if tracker is None:
        tracker = Tracker(mapper)
    rows = []
    for i in range(*bounds):
        t = time.monotonic()
        gray = cv2.imread(str(image_file(split, i)), 0)
        p = features["p"][off[i] : off[i + 1]]
        h, _ = tracker.step(gray, p, {k: v[i] for k, v in matches.items()}, dt[i])
        rows.append((h, 1000 * (time.monotonic() - t)))
    return rows


def signature(tracker):
    """Точное сравнение последовательного состояния на стыках блоков."""
    digest = hashlib.sha256()
    for row, detail in tracker.parents:
        for array in (row, *detail):
            digest.update(str((array.shape, array.dtype)).encode())
            digest.update(array.tobytes())
    if tracker.last is not None:
        digest.update(tracker.last.tobytes())
    return digest.digest()


def block(bounds, tracker=None):
    left, _right = bounds
    if tracker is None:
        tracker = Tracker(mapper)
        clip((max(0, left - 12), left), tracker)
    before = signature(tracker)
    rows = clip(bounds, tracker)
    return before, rows, tracker


def continuous(n, workers):
    # Начальное состояние рассчитываем предположительно. При несовпадении хотя бы
    # одного байта выполняем весь блок от фактического состояния предыдущего.
    tasks = [(i, min(n, i + 257)) for i in range(0, n, 257)]
    previous = Tracker(mapper)
    rows = []
    repeated = 0
    with get_context("fork").Pool(workers) as pool:
        for bounds, (before, part, last) in zip(
            tasks, pool.imap(block, tasks), strict=True
        ):
            if before != signature(previous):
                repeated += 1
                _, part, last = block(bounds, previous)
            rows.extend(part)
            previous = last
    print("Проверено блоков", len(tasks), "пересчитано", repeated, flush=True)
    return rows


def run(name, workers=6):
    global split, features, off, matches, dt
    tag = name
    name = name.removesuffix("_12")
    mapper.direct_only = tag != name
    split = name
    matches = dict(np.load(ROOT / "matches" / (name + ".npz")))
    features = read(name, ["p", "counts"])
    off = np.r_[0, np.cumsum(features["counts"])]
    n = len(off) - 1
    assert n == len(matches["view"])
    # Для Studio берём интервалы самой записи, включая её подвыборки.
    source = (
        ROOT.parent / "studio/drives" / name.split("-", 1)[1]
        if name.startswith(("ood-", "room-"))
        else ROOT / name
    )
    dt = np.load(source / "dt.npy")[:n]
    assert len(dt) == n and np.all(dt > 0)
    start = time.monotonic()
    size = 80 if name in ("train", "dev", "test", "aug") else n
    tasks = [(i, min(n, i + size)) for i in range(0, n, size)]
    if name == "blind":
        result = continuous(n, workers)
    elif len(tasks) > 1:
        with get_context("fork").Pool(workers) as pool:
            result = [row for seq in pool.imap(clip, tasks) for row in seq]
    else:
        result = clip(tasks[0])
    h, ms = zip(*result, strict=True)
    lengths = np.array(list(map(len, h)))
    flat = np.vstack(h)
    assert np.isfinite(flat).all()
    np.savez(ROOT / ("seq_" + tag + ".npz"), h=flat, lengths=lengths, ms=ms, dt=dt)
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
        run(name)
