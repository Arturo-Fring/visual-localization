"""Восстановление смежных звеньев, без информации о пройденном расстоянии."""

import json
import sys
import time
from functools import lru_cache

import numpy as np
from build import register
from rigid import UV, check, direct, image, project, refine, summary
from sensors import B, Sensor, reference
from vision import lift, match, move


def photometric(T, x, y, K):
    z, g = x
    w, h = y
    p = lift(UV, w, K)
    q = move(p, T)
    i, j, d, ok = project(q, z, K)
    ok &= (p[:, 2] > 0.25) & (p[:, 2] < 8)
    if ok.sum() < 200:
        return 100
    r = np.abs(g[j, i].astype(float) - h[UV[:, 1], UV[:, 0]])
    return np.mean(
        np.minimum(r[ok], 30) + 20 * np.minimum(abs(d[ok] - q[ok, 2]) / 0.1, 1)
    )


def estimate(a, b, x, y, K):
    r = direct(a, b)
    s = register(a[:2], b[:2], K)
    trials = []
    for mode, h in [("3d", r), ("pnp", s)]:
        if h is None:
            continue
        if trials and np.linalg.norm(h[0] - trials[0][1]) < 0.05:
            continue
        trials.append((mode, h[0]))

    def quality(T):
        return photometric(T, x, y, K) + photometric(np.linalg.inv(T), y, x, K)

    if not trials or min(quality(t) for _, t in trials) > 20 or not s:
        trials.append(("zero", np.eye(4)))
    candidates = []
    for mode, t in trials:
        T = refine(t, x, y, K)
        if T is not None:
            candidates.append((quality(T), mode, T))
    if not candidates:
        return dict(ok=False)
    score, mode, T = min(candidates, key=lambda u: u[0])
    c = check(T, x, y, K)
    i, j = match(a[1], b[1]).T
    good = np.linalg.norm(a[0][i] - move(b[0][j], T), axis=1) < 0.09
    n = int(good.sum())
    ok = (
        c["rays"] >= 450
        and c["conflict"] < 0.05
        and c["hit"] > 0.65
        and c["photo"] > 0.5
        and n >= 6
    )
    return dict(
        ok=ok,
        mode=mode,
        score=score,
        n=n,
        T=T.tolist(),
        **c,
        raw=summary(a, r) if r else None,
    )


def run(site):
    f = Sensor(site)
    ids = f.survey()
    start = time.perf_counter()

    @lru_cache(2)
    def data(i):
        return reference(f, i), image(f, i)

    path = B / (site + "-dense.jsonl")
    done = len(path.read_text().splitlines()) if path.exists() else 0
    with path.open("a") as log:
        for i, j in zip(ids[done:], ids[done + 1 :]):
            a, x = data(i)
            b, y = data(j)
            row = estimate(a, b, x, y, f.K)
            print(json.dumps(dict(i=i, j=j, **row)), file=log, flush=True)
            if i % 100 == 0:
                print(site, i, time.perf_counter() - start, flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        run(s)
